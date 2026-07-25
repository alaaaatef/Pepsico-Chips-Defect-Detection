from src.dataset import ChipsDataset

dataset = ChipsDataset("data/Train")

print("Number of Images:", len(dataset))

print("First Sample:")
print(dataset.samples[0])