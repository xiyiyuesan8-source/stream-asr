import argparse
import queue
import threading
import time
import wave
from typing import Iterator, Optional

import grpc
import sounddevice as sd

from stream_asr.proto import uxspeech_pb2, uxspeech_pb2_grpc


def make_streaming_config(sample_rate: int, language_code: str = 'zh-CN') -> uxspeech_pb2.StreamingRecognizeRequest:
	cfg = uxspeech_pb2.StreamingRecognitionConfig(
		config=uxspeech_pb2.RecognitionConfig(
			encoding=uxspeech_pb2.RecognitionConfig.LINEAR16,
			sample_rate_hertz=sample_rate,
			language_code=language_code,
			enable_automatic_punctuation=True,
		),
		interim_results=True,
	)
	return uxspeech_pb2.StreamingRecognizeRequest(streaming_config=cfg)


def request_generator_from_queue(q: queue.Queue, sample_rate: int, language_code: str) -> Iterator[uxspeech_pb2.StreamingRecognizeRequest]:
	# First yield the streaming configuration
	yield make_streaming_config(sample_rate, language_code)

	while True:
		chunk = q.get()
		if chunk is None:
			break
		yield uxspeech_pb2.StreamingRecognizeRequest(audio_content=chunk)


def file_producer(wav_path: str, q: queue.Queue, chunk_size: int) -> None:
	with wave.open(wav_path, 'rb') as wf:
		channels = wf.getnchannels()
		sampwidth = wf.getsampwidth()  # bytes per sample
		sample_rate = wf.getframerate()

		bytes_per_frame = channels * sampwidth
		# compute number of frames to read so we read roughly chunk_size bytes
		frames_per_chunk = max(1, chunk_size // bytes_per_frame)

		while True:
			data = wf.readframes(frames_per_chunk)
			if not data:
				break
			q.put(data)
	q.put(None)


def mic_producer(q: queue.Queue, chunk_size: int, channels: int = 1, samplerate: int = 16000, dtype: str = 'int16') -> None:
	# RawInputStream provides bytes, match channels and dtype
	buffer = bytearray()

	def callback(indata, frames, time_info, status):
		nonlocal buffer
		if status:
			print(f"Input status: {status}")
		# indata is a CFFI buffer (RawInputStream) or numpy array; convert to bytes
		# Use bytes(indata) which works for both buffer-like and numpy array
		b = bytes(indata)
		buffer.extend(b)
		while len(buffer) >= chunk_size:
			q.put(bytes(buffer[:chunk_size]))
			buffer = buffer[chunk_size:]

	with sd.RawInputStream(samplerate=samplerate, blocksize=0, dtype=dtype, channels=channels, callback=callback):
		print("Recording from microphone. Press Ctrl+C to stop...")
		try:
			while True:
				time.sleep(0.1)
		except KeyboardInterrupt:
			# flush buffer
			if buffer:
				q.put(bytes(buffer))
			q.put(None)


def print_responses(responses: Iterator[uxspeech_pb2.StreamingRecognizeResponse]) -> None:
	"""Iterate responses and print streaming results."""
	try:
		for response in responses:
			for r in response.results:
				alt = r.alternative
				if alt is None:
					continue
				transcript = alt.transcript
				print(f"[final={r.is_final}] {transcript}")
				# Print word-level information if present
				if alt.words:
					for w in alt.words:
						start = w.start_time if w.start_time is not None else None
						end = w.end_time if w.end_time is not None else None
						print(f"  word={w.word} start={start} end={end}")
	except grpc.RpcError as e:
		print(f"gRPC error: {e}")


def main() -> None:
	parser = argparse.ArgumentParser(description="Demo streaming client for UxSpeech")
	parser.add_argument('--host', default='192.168.1.24', help='Server host')
	parser.add_argument('--port', default=50018, type=int, help='Server port')
	parser.add_argument('--wav', default=None, help='Path to WAV file to stream')
	parser.add_argument('--chunk-size', default=3200, type=int, help='Chunk size in bytes')
	parser.add_argument('--channels', default=1, type=int, help='Channels (for mic)')
	parser.add_argument('--samplerate', default=16000, type=int, help='Sample rate (Hz)')
	parser.add_argument('--language', default='zh-CN', help='Language code')
	args = parser.parse_args()

	q: queue.Queue[Optional[bytes]] = queue.Queue()

	if args.wav:
		# start file producer
		t = threading.Thread(target=file_producer, args=(args.wav, q, args.chunk_size), daemon=True)
		t.start()
		# sample rate from wav file
		with wave.open(args.wav, 'rb') as wf:
			samplerate = wf.getframerate()
	else:
		# mic producer in thread
		t = threading.Thread(target=mic_producer, args=(q, args.chunk_size, args.channels, args.samplerate), daemon=True)
		t.start()
		samplerate = args.samplerate

	target = f"{args.host}:{args.port}"
	channel = grpc.insecure_channel(target)
	stub = uxspeech_pb2_grpc.UxSpeechStub(channel)

	# Create request iterator based on queue
	req_iter = request_generator_from_queue(q, samplerate, args.language)

	print(f"Streaming to {target} using chunk size {args.chunk_size} bytes and sample rate {samplerate}")
	responses = stub.StreamingRecognize(req_iter)

	print_responses(responses)


if __name__ == '__main__':
	main()
