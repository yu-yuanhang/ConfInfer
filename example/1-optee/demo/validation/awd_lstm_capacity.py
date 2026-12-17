#!/usr/bin/env python3
"""Static AWD-LSTM FP32 budget, not a measured ModelImage size."""

import argparse
import json


def budget(vocabulary, sequence, batch):
    layers = []
    for inputs, hidden in ((400, 1150), (1150, 1150), (1150, 400)):
        weights = 4 * hidden * (inputs + hidden)
        biases = 8 * hidden  # PyTorch bias_ih and bias_hh
        layers.append(dict(inputs=inputs, hidden=hidden,
                           weight_elements=weights, bias_elements=biases))
    embedding = vocabulary * 400
    recurrent = sum(x['weight_elements'] + x['bias_elements'] for x in layers)
    logical = embedding + recurrent + vocabulary
    raw = logical * 4
    # Existing Linear packs NR=8 output channels and one bias per channel.
    # This is a proposed extra view of the tied parameter, not implemented yet.
    packed_decoder = ((vocabulary + 7) // 8 * 8) * (400 + 1) * 4
    state = batch * 2 * (1150 + 1150 + 400) * 4
    logits = sequence * batch * vocabulary * 4
    estimate = raw + packed_decoder + state + logits
    return dict(
        kind='static design budget; not Builder output or performance test',
        vocabulary=vocabulary, sequence=sequence, batch=batch, layers=layers,
        logical_parameters=logical, raw_parameter_bytes=raw,
        additional_packed_decoder_bytes=packed_decoder,
        one_hidden_cell_state_set_bytes=state, all_step_logits_bytes=logits,
        selected_components_bytes=estimate,
        selected_components_mib=estimate / (1024 * 1024),
        raw_parameters_fit_current_128mib_window=raw <= 128 * 1024 * 1024,
        image_only_l3_tables_four_instances=(
            (estimate + 2 * 1024 * 1024 - 1) // (2 * 1024 * 1024) * 4),
        exclusions=['Image metadata/alignment', 'recurrent packing padding/bias',
                    'activation and gate workspace', 'old/new state buffering',
                    'prepare peak', 'TA private/command mapping page tables'],
        assumptions=['tied embedding stored once in native layout',
                     'separate packed decoder view',
                     'recurrent packing replaces native weights when legal',
                     'all-step decoder logits retained'],
    )


def positive(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError('must be positive')
    return value


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vocabulary', type=positive, required=True)
    parser.add_argument('--sequence', type=positive, default=32)
    parser.add_argument('--batch', type=positive, default=1)
    args = parser.parse_args()
    print(json.dumps(budget(args.vocabulary, args.sequence, args.batch), indent=2))
