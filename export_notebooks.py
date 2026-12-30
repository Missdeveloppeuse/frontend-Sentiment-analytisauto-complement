# Collez chaque bloc dans une NOUVELLE cellule à la fin du notebook correspondant,
# après l'entraînement, puis téléchargez les fichiers produits.

# ===== notebookdeepfinal =====
import json, pickle, tensorflow as tf
b_gru_model.save("sentiment.keras", include_optimizer=False)
pickle.dump(tokenizer, open("tokenizer_sentiment.pkl", "wb"))
json.dump({"maxlen": int(x_train.shape[1])}, open("config_sentiment.json", "w"))
print(tf.__version__)

# ===== notebookfrench =====
import pickle, tensorflow as tf
lstm_model.save("francais.keras", include_optimizer=False)
pickle.dump(tokenizer, open("tokenizer_francais.pkl", "wb"))
print(tf.__version__)

# ===== notebookwolof =====
import pickle, tensorflow as tf
lstm_model.save("wolof.keras", include_optimizer=False)
pickle.dump(tokenizer, open("tokenizer_wolof.pkl", "wb"))
print(tf.__version__)
