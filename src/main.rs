use kalosm::{language::*, sound::{AsyncSourceTranscribeExt, MicInput, Whisper}, vision::{Wuerstchen, WuerstchenInferenceSettings}};
use std::path::Path;
use kalosm_ocr::*;

#[tokio::main]
async fn main() {
    ocr().await
}

pub async fn _image_generation() {
    let model = Wuerstchen::builder()
        .build()
        .await
        .unwrap();

    let settings = WuerstchenInferenceSettings::new(
        "A cat with a fish"
    );

    let mut images = model.run(settings);
    while let Some(image) = images.next().await {
        if let Some(buf) = image.generated_image() {
            buf.save(&format!("{}.png", image.sample_num())).unwrap();
        }
    }
}

pub async fn _audio_transcription() {
    let model = Whisper::new()
        .await.unwrap();

    let mic = MicInput::default();
    let stream = mic.stream();

    let mut text_stream = stream.transcribe(model);

    text_stream.to_std_out().await.unwrap();
}

pub async fn ocr() {
    let mut model = Ocr::builder().build().await.unwrap();

    let image_path = Path::new("./examples/test2.png");
    let image = image::open(image_path)
        .unwrap();

    let text = model
        .recognize_text(OcrInferenceSettings::new(image))
        .unwrap();

    println!("Got from image: {}", text);
}

pub async fn _process_text() {
    let model = Llama::new_chat()
        .await
        .expect("Failed to load model");

    let mut chat = model
        .chat()
        .with_system_prompt("The assistant will act like a professor");
    
    loop {
        let input = prompt_input("\n> ").expect("Failed to read input");

        chat(&input)
            .to_std_out()
            .await
            .expect("Generation failed");

        println!();
    }
}