//! Guest MMIO executed on CPU workers. The board owns devices between windows
//! to advance deadlines, publish outputs and inspect or checkpoint state.
use super::memory::DmaView;
use fujimod_emulator_cpu::SharedMmio;
use fujimod_emulator_devices::{
    Cx, Device, Host, PostedWrite, Record, graph::Mapping, graphics::scanout::Frame,
};
use std::sync::{
    Arc, Mutex, RwLock,
    atomic::{AtomicBool, Ordering},
};

type Model = Option<Box<dyn Device>>;

/// CPU callbacks only see the worker slot. The board transfers the model
/// while every CPU is stopped and recovers it before observing the bus.
pub(super) struct DeviceSlot {
    pub(super) board: Model,
    pub(super) worker: Arc<WorkerDevice>,
}
pub(super) struct WorkerDevice {
    pub(super) model: Mutex<Model>,
    touched: AtomicBool,
}
impl DeviceSlot {
    pub(super) fn new(model: Box<dyn Device>) -> Self {
        Self {
            board: Some(model),
            worker: Arc::new(WorkerDevice {
                model: Mutex::new(None),
                touched: AtomicBool::new(false),
            }),
        }
    }
    pub(super) fn lend(&mut self) {
        let mut slot = self.worker.model.lock().unwrap();
        debug_assert!(slot.is_none());
        *slot = self.board.take();
    }
    pub(super) fn recover(&mut self) -> bool {
        self.board = self.worker.model.lock().unwrap().take();
        self.worker.touched.swap(false, Ordering::Relaxed)
    }
}
impl std::ops::Deref for DeviceSlot {
    type Target = dyn Device;
    fn deref(&self) -> &Self::Target {
        self.board
            .as_deref()
            .expect("device has not reached the window barrier")
    }
}
impl std::ops::DerefMut for DeviceSlot {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.board
            .as_deref_mut()
            .expect("device has not reached the window barrier")
    }
}

pub(super) struct Route {
    pub(super) mapping: Mapping,
    pub(super) id: usize,
    pub(super) target: Arc<WorkerDevice>,
}
#[derive(Default)]
pub(super) struct WindowServices {
    current: RwLock<Option<Window>>,
}
struct Window {
    dma: DmaView,
    workers: usize,
    pending: Mutex<Vec<(u64, Effect)>>,
}
impl WindowServices {
    pub(super) fn begin(&self, dma: DmaView, workers: usize) {
        let mut window = self.current.write().unwrap();
        assert!(window.is_none());
        *window = Some(Window {
            dma,
            workers,
            pending: Mutex::new(Vec::new()),
        });
    }

    pub(super) fn finish(&self) -> Vec<(u64, Effect)> {
        self.current
            .write()
            .unwrap()
            .take()
            .map_or_else(Vec::new, |window| window.pending.into_inner().unwrap())
    }
}

pub(super) struct Port {
    pub(super) services: Arc<WindowServices>,
    pub(super) routes: Vec<Route>,
    pub(super) core: usize,
    pub(super) base: u64,
}
impl SharedMmio for Port {
    fn access(
        &self,
        tick: u64,
        offset: u64,
        size: u32,
        value: Option<u64>,
    ) -> Option<Result<u64, String>> {
        let address = self.base.checked_add(offset)?;
        let end = address.checked_add(u64::from(size))?;
        let route = self
            .routes
            .iter()
            .find(|r| r.mapping.base <= address && end <= r.mapping.base + r.mapping.size)?;
        let window = self.services.current.read().unwrap();
        let window = window.as_ref()?;
        let mut model = route.target.model.lock().unwrap();
        let model = model.as_deref_mut()?;
        if !matches!(size, 1 | 2 | 4 | 8) {
            return Some(Err("invalid worker MMIO access width".into()));
        }
        let mask = u64::MAX >> (64 - size * 8);
        route.target.touched.store(true, Ordering::Relaxed);
        if value.is_none()
            && let Some(word) = model.read_without_advance(address, size as u8, tick)
        {
            return Some(Ok(word & mask));
        }
        let mut host = AccessHost {
            tick,
            window,
            effects: Vec::new(),
        };
        let mut cx = Cx::new(&mut host, self.core, 0, route.id);
        // Device deadlines are fired by the board at the barrier.
        let result = if let Some(word) = value {
            model.write(&mut cx, address, size as u8, word & mask);
            0
        } else {
            model.read(&mut cx, address, size as u8) & mask
        };
        let unsupported = cx.is_unmodeled();
        let refusal = cx.take_refusal();
        let posted = cx.take_posted_writes();
        drop(cx);
        host.effects.extend(posted.into_iter().map(Effect::Posted));
        if !host.effects.is_empty() {
            window
                .pending
                .lock()
                .unwrap()
                .extend(host.effects.into_iter().map(|e| (tick, e)));
        }
        if unsupported || refusal.is_some() {
            let message = refusal.as_deref().unwrap_or("unmodeled access");
            return Some(Err(format!(
                "{} CPU{} {} {address:#x}/{size} at tick {tick}: {message}",
                model.name(),
                self.core,
                if value.is_some() { "write" } else { "read" },
            )));
        }
        Some(Ok(result))
    }
}

pub(super) enum Effect {
    Schedule { device: usize, at: u64, token: u64 },
    SpiLevel(u32, bool),
    SpiPulse(u32),
    CoreLevel(usize, u32, bool),
    CorePulse(usize, u32),
    Reset(usize, bool),
    Decode(usize, usize),
    Write(u64, Vec<u8>),
    Frame(Frame),
    Output(usize, serde_json::Value),
    Record(Record),
    Console(String),
    Log(String),
    Posted(PostedWrite),
    Pause,
    PowerOff,
}
impl Effect {
    pub(super) fn apply(
        self,
        bus: &mut super::bus::Bus,
        host: &mut super::Services<'_>,
    ) -> Result<(), String> {
        match self {
            Self::Schedule { device, at, token } => {
                host.schedule(device, at.max(host.now()), token)
            }
            Self::SpiLevel(line, high) => host.set_irq(line, high),
            Self::SpiPulse(line) => host.pulse_irq(line),
            Self::CoreLevel(core, line, high) => host.set_core_irq(core, line, high)?,
            Self::CorePulse(core, line) => host.raise_irq(core, line)?,
            Self::Reset(core, asserted) => host.reset_core(core, asserted)?,
            Self::Decode(decoder, choice) => host.select_memory(decoder, choice)?,
            Self::Write(address, bytes) => host.ram_write(address, &bytes)?,
            Self::Frame(frame) => host.scanout(frame)?,
            Self::Output(output, value) => host.output_status(output, value)?,
            Self::Record(record) => host.record(record),
            Self::Console(line) => host.console(&line),
            Self::Log(line) => host.log(&line),
            Self::Posted(write) => {
                bus.access(
                    host,
                    usize::MAX,
                    0,
                    write.address,
                    write.size,
                    Some(write.value),
                )?;
            }
            Self::Pause => host.host_pause.set(true),
            Self::PowerOff => host.power_off()?,
        }
        Ok(())
    }
}

struct AccessHost<'a> {
    tick: u64,
    window: &'a Window,
    effects: Vec<Effect>,
}
impl Host for AccessHost<'_> {
    fn now(&self) -> u64 {
        self.tick
    }
    fn request_pause(&mut self) -> Result<(), String> {
        self.effects.push(Effect::Pause);
        Ok(())
    }
    fn power_off(&mut self) -> Result<(), String> {
        self.effects.push(Effect::PowerOff);
        Ok(())
    }
    fn compute_workers(&self) -> usize {
        self.window.workers
    }
    fn schedule(&mut self, device: usize, at: u64, token: u64) {
        self.effects.push(Effect::Schedule { device, at, token });
    }
    fn set_irq(&mut self, line: u32, high: bool) {
        self.effects.push(Effect::SpiLevel(line, high));
    }
    fn pulse_irq(&mut self, line: u32) {
        self.effects.push(Effect::SpiPulse(line));
    }
    fn raise_irq(&mut self, core: usize, line: u32) -> Result<(), String> {
        self.effects.push(Effect::CorePulse(core, line));
        Ok(())
    }
    fn set_core_irq(&mut self, core: usize, line: u32, high: bool) -> Result<(), String> {
        self.effects.push(Effect::CoreLevel(core, line, high));
        Ok(())
    }
    fn reset_core(&mut self, core: usize, asserted: bool) -> Result<(), String> {
        self.effects.push(Effect::Reset(core, asserted));
        Ok(())
    }
    fn select_memory(&mut self, decoder: usize, choice: usize) -> Result<(), String> {
        self.effects.push(Effect::Decode(decoder, choice));
        Ok(())
    }
    fn ram_read(&self, address: u64, out: &mut [u8]) -> Result<(), String> {
        self.window.dma.read(address, out)?;
        let end = address
            .checked_add(out.len() as u64)
            .ok_or("DMA read overflow")?;
        let pending = self.window.pending.lock().unwrap();
        for effect in pending
            .iter()
            .filter(|(at, _)| *at <= self.tick)
            .map(|(_, e)| e)
            .chain(self.effects.iter())
        {
            if let Effect::Write(target, bytes) = effect {
                let start = address.max(*target);
                let stop = end.min(target.saturating_add(bytes.len() as u64));
                if start < stop {
                    let offset = (start - address) as usize;
                    let source = (start - target) as usize;
                    let count = (stop - start) as usize;
                    out[offset..offset + count].copy_from_slice(&bytes[source..source + count]);
                }
            }
        }
        Ok(())
    }
    fn ram_write(&mut self, address: u64, bytes: &[u8]) -> Result<(), String> {
        self.window.dma.check_write(address, bytes.len())?;
        self.effects.push(Effect::Write(address, bytes.to_vec()));
        Ok(())
    }
    fn scanout(&mut self, frame: Frame) -> Result<(), String> {
        self.effects.push(Effect::Frame(frame));
        Ok(())
    }
    fn output_status(&mut self, output: usize, status: serde_json::Value) -> Result<(), String> {
        self.effects.push(Effect::Output(output, status));
        Ok(())
    }
    fn record(&mut self, record: Record) {
        self.effects.push(Effect::Record(record));
    }
    fn console(&mut self, line: &str) {
        self.effects.push(Effect::Console(line.into()));
    }
    fn log(&mut self, line: &str) {
        self.effects.push(Effect::Log(line.into()));
    }
}
