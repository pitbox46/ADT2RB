import librosa
import mido
import numpy as np


def time_to_beat(note_time, beat_times):
    idx = np.searchsorted(beat_times, note_time) - 1

    if idx < 0:
        return 0.0
    if idx >= len(beat_times) - 1:
        return float(len(beat_times) - 1)

    beat_start = beat_times[idx]
    beat_end = beat_times[idx + 1]

    frac = (note_time - beat_start) / (beat_end - beat_start)
    return idx + frac


def extend_beats_to_end(beat_times, audio_length):
    if len(beat_times) < 2:
        return beat_times

    last_interval = beat_times[-1] - beat_times[-2]

    while beat_times[-1] < audio_length:
        beat_times = np.append(beat_times, beat_times[-1] + last_interval)

    return beat_times


def detect_beat_and_tempo_map(audio_path, sr=44100):
    y, sr = librosa.load(audio_path, sr=sr, mono=True)

    # Get the beats' position in frames
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr, units="frames")
    # Get the beats' position in seconds
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)

    # Make sure the map goes to the end of the song
    audio_length = librosa.get_duration(y=y, sr=sr)
    beat_times = extend_beats_to_end(beat_times, audio_length)

    # Gather the instantaneous BPM between beats
    tempos = []
    for i in range(1, len(beat_times)):
        interval = beat_times[i] - beat_times[i - 1]
        tempos.append(60.0 / interval)

    tempos = np.array(tempos)

    return beat_times, tempos


def smooth_tempo(
    beat_times,
    bpms,
    threshold: float = 0.5,
):
    """
    Detects changes in the BPM larger than the specified threshold.
    Returns the beat position of the BPM change and the BPM.
    """
    ticks = [0]
    tempos = [bpms[0]]

    for i in range(1, len(bpms)):
        if abs(bpms[i] - tempos[-1]) > threshold:
            ticks.append(i)
            tempos.append(bpms[i])

    return np.array(ticks), np.array(tempos)


def extract_notes_as_seconds(input_mid_path: str, bpm: float = 120):
    """
    Takes a MIDI with 120bpm and extracts notes in terms of absolute seconds
    """
    mid = mido.MidiFile(input_mid_path)

    ppq = mid.ticks_per_beat

    # Find initial tempo (default 120 if none)
    tempo = int(60000000 / bpm)  # default 120 BPM in microseconds
    for track in mid.tracks:
        for msg in track:
            if msg.type == "set_tempo":
                tempo = msg.tempo
                break

    notes = []

    for track in mid.tracks:
        abs_tick = 0
        note_stack = {}

        for msg in track:
            abs_tick += msg.time

            if msg.type == "note_on" and msg.velocity > 0:
                note_stack.setdefault(msg.note, []).append((abs_tick, msg.velocity))

            elif msg.type in ("note_off",) or (
                msg.type == "note_on" and msg.velocity == 0
            ):
                if msg.note in note_stack and note_stack[msg.note]:
                    start_tick, vel = note_stack[msg.note].pop(0)

                    start_sec = mido.tick2second(start_tick, ppq, tempo)

                    notes.append(
                        {
                            "pitch": msg.note,
                            "start": start_sec,
                            "velocity": vel,
                        }
                    )

    return notes


def add_beat_map(
    midi_in: str,
    audio_in: str,
    ppq: int = 480,
    subdivision: int = 4,
    note_duration: float = 0.24,
) -> mido.MidiFile:
    # Tempo and beatmap stuff
    beat_times, tempos = detect_beat_and_tempo_map(audio_in)
    tempo_beats, tempos = smooth_tempo(beat_times, tempos)

    notes = extract_notes_as_seconds(midi_in)
    midi_out = mido.MidiFile(type=1)
    midi_out.ticks_per_beat = ppq

    tempo_track = mido.MidiTrack()
    note_track = mido.MidiTrack()

    midi_out.tracks.append(tempo_track)
    midi_out.tracks.append(note_track)
    last_tick = 0

    for beat, bpm in zip(tempo_beats, tempos):
        tick = int(round(beat * ppq))

        if tick < last_tick:
            raise ValueError("Tempo change beats must increase")

        delta = tick - last_tick

        tempo_track.append(
            mido.MetaMessage(
                "set_tempo",
                tempo=mido.bpm2tempo(float(bpm)),
                time=delta,
            )
        )

        last_tick = tick

    # --- NOTE COLLECTION ---
    note_events = []

    duration_ticks = int(round(note_duration * ppq))
    for note in notes:
        t = note["start"]
        pitch = note["pitch"]
        vel = note["velocity"]
        # Convert seconds → beat position
        beat_pos = time_to_beat(t, beat_times)

        # Quantize
        beat_pos = round(beat_pos * subdivision) / subdivision

        # Convert beat → tick
        tick = int(round(beat_pos * ppq))

        note_events.append((tick, "note_on", pitch, vel))
        note_events.append((tick + duration_ticks, "note_off", pitch, 0))

    # Sort by tick position
    note_events.sort(key=lambda x: x[0])

    # --- WRITE DELTA TIMES ---
    last_tick = 0

    for tick, msg_type, pitch, vel in note_events:
        delta = tick - last_tick
        note_track.append(
            mido.Message(
                msg_type,
                note=int(pitch),
                velocity=int(vel),
                time=delta,
            )
        )
        last_tick = tick

    return midi_out
