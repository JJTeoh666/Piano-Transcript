# Piano model release requirements

## Colab training commands

For every new model version, follow the V15 Colab command format. Write each start or resume training command on one line beginning with `!python`. Use `!python -u -m piano_ml train ...` as the template.

## Release archives

Package the training code and the MAESTRO dataset in two separate `.tar` files. Keep the MAESTRO audio, MIDI, and dataset metadata in the data archive.
