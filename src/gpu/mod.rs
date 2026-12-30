//! Internal shared wgpu infrastructure for the model GPU backends.
//!
//! Model modules keep their own shaders, plans, limits and scheduling; this
//! module holds the reusable adapter, buffer, upload/readback, binding and
//! dispatch helpers so no model imports GPU infrastructure through another.

pub mod bindings;
pub mod buffers;
pub mod device;
pub mod dispatch;
pub mod layout;
pub mod readback;
pub mod shaders;
pub mod upload;
