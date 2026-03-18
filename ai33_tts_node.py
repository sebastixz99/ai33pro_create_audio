import os
import io
import json
import time
import uuid
import tempfile
import requests
import numpy as np
import torch

try:
    import folder_paths
except ImportError:
    folder_paths = None

try:
    import torchaudio
except Exception:
    torchaudio = None

try:
    import soundfile as sf
except Exception:
    sf = None

try:
    from pydub import AudioSegment
except Exception:
    AudioSegment = None


class AI33TextToSpeech:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_key": ("STRING", {
                    "multiline": False,
                    "default": ""
                }),
                "voice_id": ("STRING", {
                    "multiline": False,
                    "default": ""
                }),
                "text": ("STRING", {
                    "multiline": True,
                    "default": "Hola, esto es una prueba de texto a voz."
                }),
                "model_id": ([
                    "eleven_multilingual_v2",
                    "eleven_turbo_v2_5",
                    "eleven_flash_v2_5"
                ], {
                    "default": "eleven_multilingual_v2"
                }),
                "output_format": ([
                    "mp3_44100_128",
                    "mp3_44100_192",
                    "pcm_16000",
                    "pcm_22050",
                    "pcm_24000",
                    "pcm_44100"
                ], {
                    "default": "mp3_44100_128"
                }),
                "voice_speed": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.7,
                    "max": 1.2,
                    "step": 0.05
                }),
                "with_transcript": ("BOOLEAN", {
                    "default": False
                }),
                "poll_interval_seconds": ("FLOAT", {
                    "default": 2.0,
                    "min": 0.5,
                    "max": 30.0,
                    "step": 0.5
                }),
                "timeout_seconds": ("INT", {
                    "default": 120,
                    "min": 10,
                    "max": 1800,
                    "step": 10
                }),
                "save_srt": ("BOOLEAN", {
                    "default": True
                }),
                "save_audio_file": ("BOOLEAN", {
                    "default": True
                }),
            }
        }

    RETURN_TYPES = ("AUDIO", "STRING", "FLOAT")
    RETURN_NAMES = ("audio", "audio_file_path", "duration")
    FUNCTION = "generate"
    CATEGORY = "audio/ai33"

    def _get_output_dir(self):
        if folder_paths is not None:
            base_dir = folder_paths.get_output_directory()
        else:
            base_dir = os.path.join(os.getcwd(), "output")

        out_dir = os.path.join(base_dir, "ai33_tts")
        os.makedirs(out_dir, exist_ok=True)
        return out_dir

    def _download_bytes(self, url, timeout=120):
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        return r.content

    def _download_file(self, url, target_path, timeout=120):
        with requests.get(url, stream=True, timeout=timeout) as r:
            r.raise_for_status()
            with open(target_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)

    def _audio_from_numpy(self, audio_np, sr):
        if audio_np.ndim == 1:
            waveform = torch.from_numpy(audio_np).float().unsqueeze(0).unsqueeze(0)
        elif audio_np.ndim == 2:
            if audio_np.shape[0] < audio_np.shape[1]:
                audio_np = audio_np.T
            waveform = torch.from_numpy(audio_np).float().unsqueeze(0)
        else:
            raise ValueError(f"Formato de audio no soportado: shape={audio_np.shape}")

        return {
            "waveform": waveform.contiguous(),
            "sample_rate": int(sr),
        }

    def _decode_audio_bytes(self, audio_bytes, file_suffix):
        last_error = None

        if torchaudio is not None:
            try:
                bio = io.BytesIO(audio_bytes)
                waveform, sr = torchaudio.load(bio)
                return {
                    "waveform": waveform.float().unsqueeze(0).contiguous(),
                    "sample_rate": int(sr),
                }
            except Exception as e:
                last_error = e

        if sf is not None:
            try:
                bio = io.BytesIO(audio_bytes)
                audio_np, sr = sf.read(bio, dtype="float32", always_2d=False)
                return self._audio_from_numpy(audio_np, sr)
            except Exception as e:
                last_error = e

        if AudioSegment is not None:
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=file_suffix) as tmp:
                    tmp.write(audio_bytes)
                    tmp_path = tmp.name

                seg = AudioSegment.from_file(tmp_path)
                samples = np.array(seg.get_array_of_samples(), dtype=np.float32)

                channels = int(seg.channels)
                frame_rate = int(seg.frame_rate)
                sample_width = int(seg.sample_width)

                max_val = float(1 << (8 * sample_width - 1))
                samples = samples / max_val

                if channels > 1:
                    samples = samples.reshape((-1, channels)).T

                return self._audio_from_numpy(samples, frame_rate)
            except Exception as e:
                last_error = e
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except Exception:
                        pass

        raise RuntimeError(
            "No pude decodificar el audio descargado. "
            "Instala al menos uno de estos soportes en el entorno de ComfyUI: "
            "`torchaudio`, `soundfile` o `pydub`+`ffmpeg`. "
            f"Ultimo error: {last_error}"
        )

    def generate(
        self,
        api_key,
        voice_id,
        text,
        model_id,
        output_format,
        voice_speed,
        with_transcript,
        poll_interval_seconds,
        timeout_seconds,
        save_srt,
        save_audio_file
    ):
        api_key = api_key.strip()
        voice_id = voice_id.strip()
        text = text.strip()

        if not api_key:
            raise ValueError("Falta api_key.")
        if not voice_id:
            raise ValueError("Falta voice_id.")
        if not text:
            raise ValueError("Falta text.")

        headers = {
            "Content-Type": "application/json",
            "xi-api-key": api_key,
        }

        create_url = f"https://api.ai33.pro/v1/text-to-speech/{voice_id}?output_format={output_format}"

        payload = {
            "text": text,
            "model_id": model_id,
            "with_transcript": with_transcript,
            "voice_settings": {
                "speed": float(voice_speed)
            }
        }

        create_resp = requests.post(create_url, headers=headers, json=payload, timeout=60)
        create_resp.raise_for_status()
        create_data = create_resp.json()

        success = create_data.get("success", False)
        task_id = create_data.get("task_id")

        if not success or not task_id:
            raise RuntimeError(
                f"Respuesta invalida al crear tarea: {json.dumps(create_data, ensure_ascii=False)}"
            )

        task_url = f"https://api.ai33.pro/v1/task/{task_id}"
        start_time = time.time()
        final_data = None

        while True:
            if (time.time() - start_time) > timeout_seconds:
                raise TimeoutError(
                    f"La tarea {task_id} no termino dentro de {timeout_seconds} segundos."
                )

            task_resp = requests.get(task_url, headers=headers, timeout=60)
            task_resp.raise_for_status()
            task_data = task_resp.json()

            status = str(task_data.get("status", "")).lower()

            if status == "done":
                final_data = task_data
                break

            if status == "error":
                raise RuntimeError(
                    f"Error en tarea TTS: {json.dumps(task_data, ensure_ascii=False)}"
                )

            time.sleep(poll_interval_seconds)

        metadata = final_data.get("metadata", {}) or {}
        audio_url = metadata.get("audio_url", "")
        srt_url = metadata.get("srt_url", "")

        if not audio_url:
            raise RuntimeError(
                f"La tarea termino pero no devolvio audio_url: {json.dumps(final_data, ensure_ascii=False)}"
            )

        audio_bytes = self._download_bytes(audio_url, timeout=120)

        file_suffix = ".mp3"
        if output_format.startswith("pcm_"):
            file_suffix = ".wav"

        audio = self._decode_audio_bytes(audio_bytes, file_suffix=file_suffix)

        waveform = audio["waveform"]
        sample_rate = audio["sample_rate"]
        samples = waveform.shape[-1]
        duration = float(samples) / float(sample_rate)

        audio_file_path = ""
        if save_audio_file or (save_srt and srt_url):
            out_dir = self._get_output_dir()
            unique_id = uuid.uuid4().hex[:10]

            if save_audio_file:
                ext = ".mp3" if not output_format.startswith("pcm_") else ".wav"
                audio_file_path = os.path.join(out_dir, f"ai33_tts_{unique_id}{ext}")
                with open(audio_file_path, "wb") as f:
                    f.write(audio_bytes)

            if save_srt and srt_url:
                srt_file_path = os.path.join(out_dir, f"ai33_tts_{unique_id}.srt")
                try:
                    self._download_file(srt_url, srt_file_path, timeout=120)
                except Exception:
                    pass

        return (audio, audio_file_path, duration)


NODE_CLASS_MAPPINGS = {
    "AI33TextToSpeech": AI33TextToSpeech
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AI33TextToSpeech": "AI33 Text To Speech"
}