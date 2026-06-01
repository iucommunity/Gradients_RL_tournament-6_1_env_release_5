from datasets import Dataset


def build_dataset(
    batch_size: int = 4,
    steps_per_epoch: int = 256,
    num_rooms: int = 100
):
    dataset_list = [{
        "prompt": f"idx={i},rid={i % num_rooms}"
    } for i in range(batch_size * steps_per_epoch)]
    
    return Dataset.from_list(dataset_list)