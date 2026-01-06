use bevy::prelude::*;
use crate::resources::{WaveShaperResource, FrequencyUpdateReceiver};
use crate::systems::{setup_wave_shaper, dispatch_wave_shaper, read_wave_shaper_results, update_frequency_from_channel};

/// Bevy plugin for the "The House" demo, integrating the WaveShaper.
pub struct TheHousePlugin;

impl Plugin for TheHousePlugin {
    fn build(&self, app: &mut App) {
        app
            .add_systems(Startup, setup_wave_shaper)
            .add_systems(Update, (
                update_frequency_from_channel.run_if(resource_exists::<FrequencyUpdateReceiver>),
                dispatch_wave_shaper.run_if(resource_exists::<WaveShaperResource>),
                read_wave_shaper_results.after(dispatch_wave_shaper).run_if(resource_exists::<WaveShaperResource>),
            ));
    }
}