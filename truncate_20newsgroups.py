import argparse
import os
from transformers import AutoTokenizer


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('-l', '--length_list', type=int, nargs='+', default=[64, 128, 256, 512])
    parser.add_argument('-d', '--data_dir', type=str, default='data_linear/20_newsgroups')
    parser.add_argument('-t', '--tokenizer', type=str, default='bert-base-uncased')
    args = parser.parse_args()
    return args


def read_data(data_path):
    labels, texts = [], []
    with open(data_path, encoding='utf-8') as f:
        for line in f:
            label, text = line.rstrip('\n').split('\t', 1)
            labels.append(label)
            texts.append(text)
    return labels, texts


def save_data(data_path, labels, texts):
    with open(data_path, 'w', encoding='utf-8') as f:
        for label, text in zip(labels, texts):
            assert '\n' not in label + text
            assert '\r' not in label + text
            assert '\t' not in label + text
            formatted_instance = '\t'.join([label, text])
            f.write(f'{formatted_instance}\n')


def truncate_texts(tokenizer, texts, max_length):
    # keep the first max_length BERT tokens, cut from the original text
    truncated_texts = []
    for i in range(0, len(texts), 1000):
        batch = texts[i:i+1000]
        encoded = tokenizer(batch, add_special_tokens=False, return_offsets_mapping=True)
        for text, offsets in zip(batch, encoded['offset_mapping']):
            if len(offsets) > max_length:
                text = text[:offsets[max_length - 1][1]]
            truncated_texts.append(text)
    return truncated_texts


def main():
    args = get_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    tokenizer.model_max_length = int(1e9)  # we cut the texts ourselves, so no length warning

    for length in args.length_list:
        new_data_dir = f'{args.data_dir}_{length}'
        os.makedirs(new_data_dir, exist_ok=True)

        for split in ['train', 'test']:
            labels, texts = read_data(os.path.join(args.data_dir, f'{split}.txt'))
            texts = truncate_texts(tokenizer, texts, length)
            save_data(os.path.join(new_data_dir, f'{split}.txt'), labels, texts)
            print(f'20_newsgroups_{length} ({split}): num_instance = {len(texts)}')


if __name__ == '__main__':
    main()
