use std::cell::Cell;

struct PendingDispatch {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    dyn_offset: Option<u32>,
    workgroups: (u32, u32, u32),
}

fn flush_batch(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pending: &mut Vec<PendingDispatch>,
    primed: &Cell<bool>,
    label: &str,
    copy: Option<(&wgpu::Buffer, u64, &wgpu::Buffer, u64, u64)>,
) {
    if pending.is_empty() && copy.is_none() {
        return;
    }
    let mut encoder =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
    if !pending.is_empty() {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        for p in pending.drain(..) {
            pass.set_pipeline(&p.pipeline);
            if let Some(off) = p.dyn_offset {
                pass.set_bind_group(0, &p.bind_group, &[off]);
            } else {
                pass.set_bind_group(0, &p.bind_group, &[]);
            }
            pass.dispatch_workgroups(p.workgroups.0, p.workgroups.1, p.workgroups.2);
        }
    }
    if let Some((src, src_off, dst, dst_off, bytes)) = copy {
        encoder.copy_buffer_to_buffer(src, src_off, dst, dst_off, bytes);
    }
    queue.submit(Some(encoder.finish()));
    if !primed.get() {
        // Drain a small initial command buffer to warm up GPU drivers cleanly
        // before issuing larger compute batches.
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        primed.set(true);
    }
}

struct GpuBatch<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    primed: &'a Cell<bool>,
    label: &'static str,
    pending: Vec<PendingDispatch>,
}

pub struct Batch<'a>(Option<GpuBatch<'a>>);

impl<'a> Batch<'a> {
    pub fn new(
        device: &'a wgpu::Device,
        queue: &'a wgpu::Queue,
        primed: &'a Cell<bool>,
        label: &'static str,
    ) -> Self {
        Self(Some(GpuBatch {
            device,
            queue,
            primed,
            label,
            pending: Vec::new(),
        }))
    }

    pub fn cpu() -> Self {
        Self(None)
    }

    pub fn dispatch(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        bind_group: &wgpu::BindGroup,
        workgroups: (u32, u32, u32),
    ) {
        self.dispatch_opt(pipeline, bind_group, None, workgroups);
    }

    pub fn dispatch_dyn(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        bind_group: &wgpu::BindGroup,
        dyn_offset: u32,
        workgroups: (u32, u32, u32),
    ) {
        self.dispatch_opt(pipeline, bind_group, Some(dyn_offset), workgroups);
    }

    fn dispatch_opt(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        bind_group: &wgpu::BindGroup,
        dyn_offset: Option<u32>,
        workgroups: (u32, u32, u32),
    ) {
        let Some(ref mut g) = self.0 else { return };
        g.pending.push(PendingDispatch {
            pipeline: pipeline.clone(),
            bind_group: bind_group.clone(),
            dyn_offset,
            workgroups,
        });
        let cap = if g.primed.get() { 256 } else { 8 };
        if g.pending.len() >= cap {
            flush_batch(g.device, g.queue, &mut g.pending, g.primed, g.label, None);
        }
    }

    pub fn finish(&mut self) {
        let Some(ref mut g) = self.0 else { return };
        flush_batch(g.device, g.queue, &mut g.pending, g.primed, g.label, None);
    }

    /// Like [`Self::finish`], but records one `copy_buffer_to_buffer` on the
    /// same command encoder after the final compute pass, so the readback copy
    /// costs no extra command buffer or queue submission.
    pub fn finish_with_copy(
        &mut self,
        src: &wgpu::Buffer,
        src_off: u64,
        dst: &wgpu::Buffer,
        dst_off: u64,
        bytes: u64,
    ) {
        let Some(ref mut g) = self.0 else { return };
        flush_batch(
            g.device,
            g.queue,
            &mut g.pending,
            g.primed,
            g.label,
            Some((src, src_off, dst, dst_off, bytes)),
        );
    }
}
