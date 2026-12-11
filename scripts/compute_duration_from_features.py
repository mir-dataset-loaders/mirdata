import json

def compute_duration_from_features(file_path):
    """
    Compute the duration of each track in a dataset from its features, this example uses the Acoustic Brainz dataset
    to compute the duration of each track from its features.
    This example should be included as a part of your make_index.py file if working on a dataset that contains only features.
    """
    with open(file_path, "r", encoding="utf-8") as fhandle:
        data = json.load(fhandle)

    audio_props = data.get("metadata", {}).get("audio_properties", {})
    length = audio_props.get("length")

    return {
        "duration_seconds": round(length, 3) if length is not None else None,
        "sample_rate": audio_props.get("sample_rate"),
        "num_channels": None,
    }


# Example usage inside your make_index.py loop:
#
# for file_path in sorted(glob.glob(features_dir)):
#     file_id = Path(file_path).stem
#     tracks[file_id] = {
#         "data": (os.path.join(*file_path.split("/")[-2:]), md5(file_path)),
#         "audio_features": {
#             "data": compute_duration_from_features(file_path),
#         },
#     }

