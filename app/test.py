import pickle

oh = pickle.load(open("models/hot_encoder.pkl", "rb"))
print("✅ Encoder trained on features:")
print(oh.feature_names_in_)
