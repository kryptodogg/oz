use bevy::prelude::*;
use crate::resources::{WaveShaperResource, InputFrequency, WgpuContext, FrequencyUpdateReceiver};
use crate::shaders::wave_shaping::WaveShaper;
use tokio::sync::broadcast;
use tracing::{info, warn, error};

use bevy::render::renderer::{RenderDevice, RenderQueue};

/// System to update InputFrequency resource from the broadcast channel
pub fn update_frequency_from_channel(
    mut frequency_res: ResMut<InputFrequency>,
    mut rx_res: ResMut<FrequencyUpdateReceiver>,
) {
    match rx_res.0.try_recv() {
        Ok(freq) => {
            frequency_res.frequency_hz = freq;
        }
        Err(broadcast::error::TryRecvError::Lagged(n)) => {
            warn!("InputFrequency receiver lagged by {} messages", n);
        }
        Err(broadcast::error::TryRecvError::Empty) => {
            // No new message
        }
        Err(broadcast::error::TryRecvError::Closed) => {
            error!("InputFrequency channel closed");
        }
    }
}

/// System to initialize WaveShaper resource using Bevy's RenderDevice
pub fn setup_wave_shaper(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
) {
    info!("Setting up WaveShaper resource...");
    let device = render_device.wgpu_device().clone();
    let queue = &*render_queue;

    // Use pollster to run async code in sync system
    match pollster::block_on(WaveShaper::new(device, queue)) {
        Ok(wave_shaper) => {
            let grid_size = wave_shaper.grid_size;
            commands.insert_resource(WaveShaperResource { wave_shaper, grid_size });
            info!("WaveShaper resource initialized successfully.");
        }
        Err(e) => {
            error!("Failed to initialize WaveShaper resource: {:?}", e);
        }
    }
}

/// System to dispatch the WaveShaper compute shader.
pub fn dispatch_wave_shaper(
    wave_shaper_res: Res<WaveShaperResource>,
    input_frequency: Res<InputFrequency>,
    render_queue: Res<RenderQueue>,
) {
    let current_freq_hz = input_frequency.frequency_hz;
    let oam_order = 1.0; 
    let simulation_radius = 5.0;
    let simulation_distance = 10.0;
    
    let frequency_to_map = current_freq_hz; 

    if let Err(e) = wave_shaper_res.wave_shaper.dispatch(
        &*render_queue,
        oam_order,
        simulation_radius,
        simulation_distance,
        frequency_to_map,
    ) {
        error!("WaveShaper dispatch failed: {:?}", e);
    }
}

/// System to read back the results from the WaveShaper compute shader.
pub fn read_wave_shaper_results(
    _wave_shaper_res: Res<WaveShaperResource>,
    _wgpu_context: Res<WgpuContext>,
) {
    // Placeholder for result reading
}