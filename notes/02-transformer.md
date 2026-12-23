# Recurrent transformer decoder

19 August 2026

## Purpose

The first three networks of this project (MLP, ConvGRU and GNN) have a higher error rate than MWPM on most of the Sycamore data. AlphaQubit (Bausch et al., Nature, 2024,
[arXiv:2310.05900](https://arxiv.org/abs/2310.05900)) is a recurrent transformer that obtained better results than previous decoders on that data. A smaller network based on
the same idea was added in order to compare it with the other three.

The ConvGRU combines the information of neighbouring detectors, and the GNN combines detectors that are connected by an error. In both cases, the information of distant
detectors needs several steps or several rounds to be combined. With attention, each detector of a round has access to all the others in one step. In addition, a state for each
stabiliser is kept between rounds.

AlphaQubit was trained with much more synthetic data before using the device data. The results of this network cannot be considered a reproduction of that work.

## Position of the detectors

The recurrent state needs to know which detector corresponds to each stabiliser in all the rounds. The position in the array cannot be used for this. In the rounds with the same
number of detectors it is consistent: position 1 is the stabiliser at (2, 2) in rounds 1 and 2. However, the first and last rounds have fewer detectors. Position 0 is the
stabiliser at (0, 4) in round 0 and the one at (2, 0) in round 1. Using the position would mix the information of different stabilisers without giving an error.

For this reason, the state is indexed with the coordinates (x, y) given by `stim`. In each round, only the states of the measured stabilisers are updated, and the others keep
their value.

## Architecture

The network is `SyndromeTransformer` in `src/models.py`. In each round:

1. The value of each detector is embedded, and a learned vector for its position is added.
2. A transformer encoder combines the detectors of the round. The padding is excluded with a mask.
3. A GRU cell updates the state of each stabiliser.

After the last round, the mean and the maximum of the states are the input of a final layer that gives the prediction. The states are not averaged between rounds, because in the
ConvGRU this removed the position of the detectors and the training did not progress.

The first three networks have between 140,000 and 193,000 parameters. The size of the transformer was selected to be similar.

## Evaluation

A unit test verifies that the coordinates of a detector are preserved between rounds with a different number of detectors. The network was then evaluated in the same three cases as
the others: uniform noise, noise with different structure, and the Sycamore data.

With uniform noise, the transformer has the highest error rate of the four networks at both distances. On the Sycamore data at distance 3 with 5 rounds, it has the lowest error rate of the
four (0.1409), and the difference with MWPM (0.1479) is inside the confidence intervals. With distance 5 and 25 rounds, its error rate is equal to not applying any correction. All the
values are in [`RESULTS.md`](RESULTS.md).
