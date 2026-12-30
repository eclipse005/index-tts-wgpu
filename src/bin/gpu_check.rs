//! Adapter listing and feature/limit report (headless).

use anyhow::Result;
use index_tts_wgpu::gpu::device::{enumerate_adapters, open_device};

fn main() -> Result<()> {
    let spec = std::env::args().nth(1);
    let (_instance, adapters) = enumerate_adapters();
    if adapters.is_empty() {
        eprintln!("no wgpu adapter");
        std::process::exit(1);
    }
    for (i, a) in adapters.iter().enumerate() {
        let info = a.get_info();
        println!(
            "#{i} {} ({:?}, {:?}, driver {})",
            info.name, info.backend, info.device_type, info.driver
        );
        let f = a.features();
        let l = a.limits();
        println!(
            "   features: shader_f16={} timestamp_query={} subgroups={} binding_array={}",
            f.contains(wgpu::Features::SHADER_F16),
            f.contains(wgpu::Features::TIMESTAMP_QUERY),
            f.contains(wgpu::Features::SUBGROUP),
            f.contains(wgpu::Features::BUFFER_BINDING_ARRAY),
        );
        println!(
            "   limits: max_buffer_size={} max_storage_binding={} max_storage_buffers={} max_compute_wg={} max_wg_dispatch={}",
            l.max_buffer_size,
            l.max_storage_buffer_binding_size,
            l.max_storage_buffers_per_shader_stage,
            l.max_compute_workgroup_size_x,
            l.max_compute_workgroups_per_dimension,
        );
    }
    let dev = open_device(spec.as_deref())?;
    println!("selected: {}", dev.report.summary());
    Ok(())
}
