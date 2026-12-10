// stream.rs - The channels that carry screen frames and audio to the page.
//
// iOS: the broadcast extension writes into App Group shared memory and video_frame.rs /
// audio_ring.rs read it into these channels. Android: the screen-capture plugin's JNI callbacks
// feed its own channel (lib.rs hands it the page's).

use serde::Serialize;
use std::sync::Arc;
use tauri::ipc::Channel;
use tokio::sync::RwLock;

/// Frame data sent through the channel to the frontend
#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FrameData {
    /// Raw JPEG bytes (sent as Uint8Array to frontend)
    #[serde(with = "serde_bytes")]
    pub frame: Vec<u8>,
    /// Unix timestamp in seconds
    pub timestamp: f64,
    pub width: u32,
    pub height: u32,
    /// Frame sequence number
    pub frame_count: u64,
}

/// Audio data sent through the channel to the frontend
#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioData {
    /// Base64-encoded f32 PCM samples
    pub samples: String,
    /// Unix timestamp in seconds
    pub timestamp: f64,
    /// Sample rate (e.g., 48000)
    pub sample_rate: u32,
    /// Number of channels (e.g., 2 for stereo)
    pub channels: u16,
    /// Audio chunk sequence number
    pub chunk_count: u64,
}

/// The page's frame and audio channels, while it's streaming.
#[derive(Clone, Default)]
pub struct StreamChannels {
    pub frame_channel: Arc<RwLock<Option<Channel<FrameData>>>>,
    pub audio_channel: Arc<RwLock<Option<Channel<AudioData>>>>,
}

impl StreamChannels {
    pub async fn set_frame_channel(&self, channel: Option<Channel<FrameData>>) {
        *self.frame_channel.write().await = channel;
    }

    pub async fn set_audio_channel(&self, channel: Option<Channel<AudioData>>) {
        *self.audio_channel.write().await = channel;
    }
}
