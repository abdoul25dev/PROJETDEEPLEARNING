# LSTM AMZN PyTorch

Charger les poids avec `safetensors.torch.load_file`, instancier `LSTMMultiSorties(18, 64, 20, 0.10)`, puis `load_state_dict`.
Le preprocessing est identique au paquet Keras : voir `config.json` et le notebook 01.
Sortie : 20 rendements normalisés, à multiplier par vol_20 du dernier jour et par `echelle_cible`.
