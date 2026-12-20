# The Loss of 0

A transformer reaches a cross-entropy loss of exactly `0.0` by being scored on zero predictions.

**Paper:** https://creakingdev.github.io/the-loss-of-0/

This is a vacuous zero. The summed loss over no predictions is an empty sum. It says nothing about model quality, the mean loss is undefined (`NaN`) in the same setting, and the gradient is zero, so nothing is learned. The paper says so.

## Reproduce

```
pip install torch
python experiment.py                        # trains the model, writes results.json
python build_paper.py --handle creakingdev  # rebuilds index.html from results.json
```

## Files

- `experiment.py` - a small decoder-only transformer, the training run and the zero-prediction measurements
- `results.json` - the output of the run the paper reports
- `paper.template.html`, `build_paper.py` - the paper; every number and figure is filled in from `results.json`
- `index.html` - the built paper, served by GitHub Pages

## License

MIT
