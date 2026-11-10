import os
from sklearn.datasets import fetch_20newsgroups


def split2name(split):
    _split2name = {'train': 'train.txt', 'test': 'test.txt'}
    return _split2name[split]

def get_texts(dataset):
    return [' '.join(text.split()) for text in dataset.data]

def get_labels(dataset):
    return [dataset.target_names[label] for label in dataset.target]
        
def save_data(data_path, data):
    with open(data_path, 'w', encoding='utf-8') as f:
        for text, label in zip(data['text'], data['labels']):
            assert '\n' not in label + text
            assert '\r' not in label + text
            assert '\t' not in label + text
            formatted_instance = '\t'.join([label, text])
            f.write(f'{formatted_instance}\n')


def main():
    data_dir = os.path.join('data_linear', '20_newsgroups')
    os.makedirs(data_dir, exist_ok=True)

    processed_data = {}

    for split in ['train', 'test']:
        dataset = fetch_20newsgroups(subset=split, remove=())

        texts = get_texts(dataset)
        labels = get_labels(dataset)

        assert len(texts) == len(labels)
        print(f'20_newsgroups ({split}): num_instance = {len(texts)}')

        processed_data[split] = {'text': texts, 'labels': labels}
  
    for split in processed_data:
        split_path = os.path.join(data_dir, split2name(split))
        save_data(split_path, processed_data[split])


if __name__ == '__main__':
    main()