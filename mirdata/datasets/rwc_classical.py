"""RWC Classical Dataset Loader

.. admonition:: Dataset Info
    :class: dropdown

    The Classical Music Database consists of 50 pieces

    * Symphonies: 4 pieces
    * Concerti: 2 pieces
    * Orchestral music: 4 pieces
    * Chamber music: 10 pieces
    * Solo performances: 24 pieces
    * Vocal performances: 6 pieces

    For more details, please visit: https://zenodo.org/records/18656623

"""

import csv
import os
from typing import BinaryIO, Optional, TextIO, Tuple

from deprecated.sphinx import deprecated
import librosa
import numpy as np
from smart_open import open
import pretty_midi


from mirdata import annotations, core, download_utils, io

# these functions are identical for all rwc datasets
from mirdata.datasets.rwc_popular import (
    load_beats,
    load_audio,
    LICENSE_INFO,
)

BIBTEX = """@inproceedings{goto2002rwc,
  title={RWC Music Database: Popular, Classical and Jazz Music Databases.},
  author={Goto, Masataka and Hashiguchi, Hiroki and Nishimura, Takuichi and Oka, Ryuichi},
  booktitle={3rd International Society for Music Information Retrieval Conference},
  year={2002},
  series={ISMIR},
}"""

INDEXES = {
    "default": "2.0",
    "test": "sample",
    "2.0": core.Index(
        filename="rwc_classical_index_2.0.json",
        url="https://zenodo.org/records/24791485/files/rwc_classical_index_2.0.json?download=1",
        checksum="92576a60d9108a65ec30e71aa0aa2a0c",
    ),
    "sample": core.Index(filename="rwc_classical_index_2.0_sample.json"),
}

REMOTES = {
    "audio": download_utils.RemoteFileMetadata(
        filename="RWC-C.zip",
        url="https://zenodo.org/records/18656623/files/RWC-C.zip?download=1",
        checksum="2ac9139c4f03a65885ae0d0d299f67f8",
    ),
    "annotation": download_utils.RemoteFileMetadata(
        filename="rwc-annotations-main.zip",
        url="https://github.com/rwc-music/rwc-annotations/archive/2b84581b0c4c80514aadf7e9025a309c91e02cc2.zip",
        checksum="40f17835554467f66de60602f72f5686",
    ),
}
DOWNLOAD_INFO = """
    This dataset is RWC Classical Database version 2.0 (released 2026).

    If you need the previous version 1.0 with its loader and annotations, install an older mirdata version:
        pip install "mirdata<=1.0.0"
"""


class Track(core.Track):
    """rwc_classical Track class

    Args:
        track_id (str): track id of the track

    Attributes:
        audio_path (str): path of the audio file
        beats_path (str): path of the beat annotation file
        piece_number (str): piece number of this Track, [1-50]
        cd_number (str): cd number of this Track, [1-6]
        track_number (str): CD track number of this Track, [1-20]
        title (str): title of this Track, 1~50
        category (str): One of 'Symphony', 'Concerto', 'Orchestral',
            'Solo', 'Chamber', 'Vocal', or blank.
        artist (str): Artist of this Track, e.g. "Chopin, Fryderyk"
        duration (float): Duration of the track in seconds
        singer_information (str): singer information of this Track, 2001~2006
        singing_language (str): singing language of this Track, 1~30
        tempo (float): tempo of this Track, 1~240
        variation (float): variation of this Track, 0~240
        live_instrument (str): live_instrument of this Track, 0~2
        drum_information (str): drum_information of this Track, 0~1
        composition_type (str): composition_type of this Track, 1~5
        main_genre (str): main_genre of this Track, 1~14
        sub_genre (str): sub_genre of this Track, 1~51
        audio_start (str): audio start time of this Track, 0~600
        audio_end (str): audio end time of this Track, 0~600

    Cached Properties:
        beats (BeatData): human-labeled beat annotations
        midi (pretty_midi.PrettyMIDI): aligned MIDI annotations
        notes (NoteData): note annotations

    """

    def __init__(self, track_id, data_home, dataset_name, index, metadata):
        super().__init__(track_id, data_home, dataset_name, index, metadata)

        self.beats_path = self.get_path("beats")
        self.audio_path = self.get_path("audio")
        self.midi_path = self.get_path("midi")

    @property
    def piece_number(self):
        return self._track_metadata.get("piece_number")

    @property
    def cd_number(self):
        return self._track_metadata.get("cd_number")

    @property
    def track_number(self):
        return self._track_metadata.get("track_number")

    @property
    def title(self):
        return self._track_metadata.get("title")

    @property
    def artist(self):
        return self._track_metadata.get("artist")

    @property
    def singer_information(self):
        return self._track_metadata.get("singer_information")

    @property
    def singing_language(self):
        return self._track_metadata.get("singing_language")

    @property
    def tempo(self):
        return self._track_metadata.get("tempo")

    @property
    def variation(self):
        return self._track_metadata.get("variation")

    @property
    def live_instrument(self):
        return self._track_metadata.get("live_instrument")

    @property
    def drum_information(self):
        return self._track_metadata.get("drum_information")

    @property
    def composer(self):
        return self._track_metadata.get("composer")

    @property
    def composition_type(self):
        return self._track_metadata.get("composition_type")

    @property
    def main_genre(self):
        return self._track_metadata.get("main_genre")

    @property
    def sub_genre(self):
        return self._track_metadata.get("sub_genre")

    @property
    def audio_start(self):
        return self._track_metadata.get("audio_start")

    @property
    def audio_end(self):
        return self._track_metadata.get("audio_end")

    @property
    def duration(self):
        return self._track_metadata.get("duration")

    @core.cached_property
    def beats(self) -> Optional[annotations.BeatData]:
        return load_beats(self.beats_path)

    @core.cached_property
    def midi(self) -> Optional[pretty_midi.PrettyMIDI]:
        return io.load_midi(self.midi_path)

    @core.cached_property
    def notes(self) -> Optional[annotations.NoteData]:
        return io.load_notes_from_midi(self.midi_path, self.midi, skip_drums=True)

    @property
    def audio(self) -> Optional[Tuple[np.ndarray, float]]:
        """The track's audio

        Returns:
            * np.ndarray - audio signal
            * float - sample rate

        """
        return load_audio(self.audio_path)


def _position_in_bar(beat_positions, beat_times):
    """Map raw rwc eat data to beat position in bar (e.g. 1, 2, 3, 4).

    Args:
        beat_positions (np.ndarray): raw rwc beat positions
        beat_times (np.ndarray): raw rwc time stamps

    Returns:
        * np.ndarray - normalized beat positions
        * np.ndarray - normalized time stamps

    """
    # Remove -1
    _beat_positions = np.delete(beat_positions, np.where(beat_positions == -1))
    beat_times_corrected = np.delete(beat_times, np.where(beat_positions == -1))

    # Create corrected array with downbeat positions
    beat_positions_corrected = np.zeros((len(_beat_positions),))
    downbeat_positions = np.where(_beat_positions == 384)[0]
    _beat_positions[downbeat_positions] = 1
    beat_positions_corrected[downbeat_positions] = 1

    # Propagate positions
    for b in range(0, len(_beat_positions)):
        if _beat_positions[b] > _beat_positions[b - 1]:
            beat_positions_corrected[b] = beat_positions_corrected[b - 1] + 1

    if not downbeat_positions[0] == 0:
        timesig_next_bar = beat_positions_corrected[downbeat_positions[1] - 1]
        for b in range(1, downbeat_positions[0] + 1):
            beat_positions_corrected[downbeat_positions[0] - b] = (
                timesig_next_bar - b + 1
            )

    return beat_positions_corrected, beat_times_corrected


@core.docstring_inherit(core.Dataset)
class Dataset(core.Dataset):
    """
    The rwc_classical dataset
    """

    def __init__(self, data_home=None, version="default"):
        super().__init__(
            data_home,
            version,
            name="rwc_classical",
            track_class=Track,
            bibtex=BIBTEX,
            indexes=INDEXES,
            remotes=REMOTES,
            download_info=DOWNLOAD_INFO,
            license_info=LICENSE_INFO,
        )

    @core.cached_property
    def _metadata(self):
        metadata_path = os.path.join(
            self.data_home,
            "rwc-annotations-2b84581b0c4c80514aadf7e9025a309c91e02cc2",
            "metadata.csv",
        )

        try:
            with open(metadata_path, "r", encoding="utf-8") as fhandle:
                reader = csv.DictReader(fhandle, delimiter=";")
                raw_data = []
                for row in reader:
                    raw_data.append(row)
        except FileNotFoundError:
            raise FileNotFoundError("Metadata not found. Did you run .download()?")

        metadata_index = {}
        for line in raw_data:
            if line["CollID"] == "C":
                track_id = line["RWCID"]
                metadata_index[track_id] = {
                    "piece_number": line["PieceNo"],
                    "cd_number": line["CDNo"],
                    "track_number": line["TrackNo"],
                    "title": line["Title"],
                    "artist": line["Artist"],
                    "singer_information": line["SingerInformation"],
                    "singing_language": line["SingingLanguage"],
                    "tempo": line["Tempo"],
                    "variation": line["Variation"],
                    "live_instrument": line["LiveInstruments"],
                    "drum_information": line["DrumInformation"],
                    "composer": line["Composer"],
                    "composition_type": line["CompositionType"],
                    "main_genre": line["GenreMain"],
                    "sub_genre": line["GenreSub"],
                    "audio_start": line["audio_start"],
                    "audio_end": line["audio_end"],
                    "duration": line["duration"],
                }
            else:
                pass

        return metadata_index

    # @deprecated(reason="Use mirdata.datasets.rwc_classical.load_audio", version="0.3.4")
    # def load_audio(self, *args, **kwargs):
    #     return load_audio(*args, **kwargs)

    # @deprecated(
    #     reason="Use mirdata.datasets.rwc_classical.load_sections", version="0.3.4"
    # )
    # def load_sections(self, *args, **kwargs):
    #     return load_sections(*args, **kwargs)

    # @deprecated(reason="Use mirdata.datasets.rwc_classical.load_beats", version="0.3.4")
    # def load_beats(self, *args, **kwargs):
    #     return load_beats(*args, **kwargs)
