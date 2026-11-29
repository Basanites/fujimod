//! The M-profile controller and its processor run on the same host thread.
use super::{Entry, Profile, window_hint};
use fujimod_emulator_cpu::{
    Cpu, ExecutionError, Exit, Hint, LocalMProfile, MProfileAction, MProfileObservation, Run,
    arm::thumb,
};
use std::{cell::RefCell, sync::Mutex};

struct Active {
    profile: Profile,
    hint: Option<Hint>,
}

thread_local! {
    static ACTIVE: RefCell<Option<Active>> = const { RefCell::new(None) };
}

#[derive(Default)]
pub(in crate::board) struct WindowProfile(Mutex<Option<Profile>>);

impl WindowProfile {
    pub(in crate::board) fn lend(&self, profile: Profile) {
        assert!(self.0.lock().unwrap().replace(profile).is_none());
    }

    pub(in crate::board) fn recover(&self) -> Option<Profile> {
        self.0.lock().unwrap().take()
    }
}

impl LocalMProfile for WindowProfile {
    fn run(
        &self,
        cpu: &dyn Cpu,
        request: Run,
        paused: &dyn Fn() -> bool,
    ) -> Result<Exit, ExecutionError> {
        let profile = self
            .recover()
            .ok_or("missing windowed M-profile controller")?;
        ACTIVE.with(|active| {
            assert!(
                active
                    .replace(Some(Active {
                        profile,
                        hint: None
                    }))
                    .is_none()
            );
            let mut observe = |observation| {
                if paused() {
                    return Ok(MProfileAction::Stop);
                }
                let mut active = active.borrow_mut();
                let active = active.as_mut().unwrap();
                let pc = u64::from(match observation {
                    MProfileObservation::Instruction { pc, .. }
                    | MProfileObservation::Recheck { pc } => pc,
                });
                if active.profile.take_pending(cpu, pc, false)? {
                    return Ok(
                        if matches!(observation, MProfileObservation::Recheck { .. }) {
                            MProfileAction::Execute
                        } else {
                            MProfileAction::Stop
                        },
                    );
                }
                let MProfileObservation::Instruction { first, .. } = observation else {
                    return Ok(MProfileAction::Execute);
                };
                if let Some(hint) = window_hint(cpu, pc, first)? {
                    active.hint = Some(hint);
                    return Ok(MProfileAction::Emulated);
                }
                match active.profile.before_instruction(cpu, pc, first)? {
                    Entry::Execute => Ok(MProfileAction::Execute),
                    entry => {
                        if matches!(entry, Entry::Wait) {
                            active.hint = Some(Hint::WaitForInterrupt);
                        }
                        Ok(MProfileAction::Emulated)
                    }
                }
            };
            let mut observe_exit = |exit| {
                let mut active = active.borrow_mut();
                let profile = &mut active.as_mut().unwrap().profile;
                match exit {
                    Exit::MProfileExceptionReturn(target) => {
                        profile.exception_return(cpu, target)?
                    }
                    Exit::Trap(trap) if matches!(trap.syndrome, thumb::INVSTATE | thumb::NOCP) => {
                        profile.usage_fault(
                            cpu,
                            trap.syndrome as u32,
                            trap.virtual_address as u32,
                        )?;
                    }
                    other => return Ok(Some(other)),
                }
                Ok(None)
            };
            let result =
                cpu.run_mprofile_batch_with_exits(request, &mut observe, &mut observe_exit);
            let Active { profile, hint } = active.take().unwrap();
            self.lend(profile);
            result.map(|exit| match (exit, hint) {
                (Exit::Stopped, Some(hint)) => Exit::Hint(hint),
                (exit, _) => exit,
            })
        })
    }
}

pub(in crate::board) const BASE: u64 = 0xe000_0000;
pub(in crate::board) const END: u64 = 0xe010_0000;

pub(in crate::board) fn access(
    cpu: &dyn Cpu,
    tick: u64,
    address: u64,
    size: u32,
    value: Option<u64>,
) -> Option<Result<u64, String>> {
    if !(BASE..END).contains(&address) {
        return None;
    }
    ACTIVE.with(|active| {
        let mut active = active.borrow_mut();
        let active = active.as_mut()?;
        Some(
            u8::try_from(size)
                .map_err(|_| "invalid M-profile MMIO width".to_owned())
                .and_then(|size| active.profile.access(cpu, address, size, value, tick)),
        )
    })
}
