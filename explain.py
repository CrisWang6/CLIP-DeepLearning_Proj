"""Print the score breakdown for the two photos in Figure 1."""

from pathlib import Path

from src.data_io import Features, load_pt
from src.scoring import score_branches


def main():
    data = Features('features')
    support = data.support(0, 16)
    test = data.test()
    folder = Path('results/reproduce/seed_0/shots_16/tip_f')
    model = load_pt(folder / 'model.pt')
    print('alpha', model['alpha'], 'beta', model['beta'])
    for name in ('Abyssinian_206', 'Birman_35'):
        i = test['image_ids'].index(f'images/{name}.jpg')
        text, cache = score_branches(test['features'][i:i+1], model['keys'],
                                     support['labels'], data.text, model['beta'])
        total = text + model['alpha'] * cache
        print(name, 'breed, text, cache, total')
        for j in (int(text.argmax()), int(total.argmax())):
            print(data.names[j], round(text[0, j].item(), 3),
                  round(cache[0, j].item(), 3), round(total[0, j].item(), 3))


if __name__ == '__main__':
    main()
