from datasets import load_dataset

dataset = load_dataset("imdb")
print("Sample reviews:")

for i in range(10):
    print(i+1, dataset["train"][i]["text"])
