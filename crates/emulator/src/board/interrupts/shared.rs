use fujimod_emulator_cpu::{InterruptPins, InterruptRegisterPort};
use fujimod_emulator_devices::gic::{InterruptController, ProcessorSecurity};
use serde_json::Value;
use std::sync::{Arc, Mutex};

/// The distributor is shared by guest register accesses and device IRQ inputs.
/// Publish its pins before releasing the distributor lock so an older output
/// cannot overwrite a concurrent assertion or deassertion.
#[derive(Clone)]
pub(in crate::board) struct SharedGic {
    model: Arc<Mutex<Box<dyn InterruptController>>>,
    pins: Arc<[Arc<InterruptPins>]>,
}

impl SharedGic {
    pub(in crate::board) fn new(
        model: Box<dyn InterruptController>,
        pins: Vec<Arc<InterruptPins>>,
    ) -> Self {
        Self {
            model: Arc::new(Mutex::new(model)),
            pins: pins.into(),
        }
    }

    pub(in crate::board) fn register_port(&self, core: usize) -> Option<Arc<dyn InterruptRegisterPort>> {
        self.pins.get(core)?;
        Some(Arc::new(RegisterPort { gic: self.clone(), core }))
    }

    fn update<T>(
        &self,
        f: impl FnOnce(&mut dyn InterruptController) -> Result<T, String>,
    ) -> Result<T, String> {
        let mut model = self.model.lock().map_err(|_| "shared GIC lock poisoned")?;
        let result = f(&mut **model)?;
        for (core, pins) in self.pins.iter().enumerate() {
            let (irq, fiq) = model.pins(core)?;
            if pins.levels() != (irq, fiq) {
                pins.publish(irq, fiq);
            }
        }
        Ok(result)
    }
}

struct RegisterPort {
    gic: SharedGic,
    core: usize,
}

impl InterruptRegisterPort for RegisterPort {
    fn access(
        &self,
        register: u16,
        value: Option<u64>,
        el3: bool,
        non_secure: bool,
    ) -> Result<(u64, bool), String> {
        self.gic.update(|model| {
            let before = model.software_interrupt_work();
            if model.tracks_processor_security() {
                model.set_processor_security(self.core, ProcessorSecurity { el3, non_secure })?;
            }
            let result = model.system(self.core, register, value)?;
            Ok((result, model.software_interrupt_work() != before))
        })
    }
}

impl InterruptController for SharedGic {
    fn pins(&self, core: usize) -> Result<(bool, bool), String> {
        self.model.lock().unwrap().pins(core)
    }
    fn sgi_pending(&self, core: usize) -> Result<bool, String> {
        self.model.lock().unwrap().sgi_pending(core)
    }
    fn software_interrupt_work(&self) -> bool {
        self.model.lock().unwrap().software_interrupt_work()
    }
    fn eligible(&self, core: usize) -> Result<Option<usize>, String> {
        self.model.lock().unwrap().eligible(core)
    }
    fn set_spi(&mut self, id: usize, high: bool) -> Result<(), String> {
        self.update(|model| model.set_spi(id, high))
    }
    fn pulse_spi(&mut self, id: usize) -> Result<(), String> {
        self.update(|model| model.pulse_spi(id))
    }
    fn set_ppi(&mut self, core: usize, id: usize, high: bool) -> Result<(), String> {
        self.update(|model| model.set_ppi(core, id, high))
    }
    fn system(&mut self, core: usize, register: u16, value: Option<u64>) -> Result<u64, String> {
        self.update(|model| model.system(core, register, value))
    }
    fn tracks_processor_security(&self) -> bool {
        self.model.lock().unwrap().tracks_processor_security()
    }
    fn set_processor_security(
        &mut self,
        core: usize,
        security: ProcessorSecurity,
    ) -> Result<(), String> {
        self.update(|model| model.set_processor_security(core, security))
    }
    fn distributor(
        &mut self,
        core: usize,
        offset: u64,
        size: u8,
        value: Option<u64>,
    ) -> Result<u64, String> {
        self.update(|model| model.distributor(core, offset, size, value))
    }
    fn cpu_interface(
        &mut self,
        core: usize,
        offset: u64,
        size: u8,
        value: Option<u64>,
    ) -> Result<u64, String> {
        self.update(|model| model.cpu_interface(core, offset, size, value))
    }
    fn redistributor(
        &mut self,
        core: usize,
        offset: u64,
        size: u8,
        value: Option<u64>,
    ) -> Result<u64, String> {
        self.update(|model| model.redistributor(core, offset, size, value))
    }
    fn save(&self) -> Value {
        self.model.lock().unwrap().save()
    }
    fn restore(&mut self, state: &Value) -> Result<(), String> {
        self.update(|model| model.restore(state))
    }
    fn boxed_clone(&self) -> Box<dyn InterruptController> {
        self.model.lock().unwrap().boxed_clone()
    }
}
