import adtof_pytorch
import beat_tracking

adtof_pytorch.transcribe_to_midi("test/song.wav", "test/tmp.mid")
midi_out = beat_tracking.add_beat_map("test/tmp.mid", "test/song.wav")
midi_out.save("test/notes.mid")
