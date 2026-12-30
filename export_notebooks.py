import pickle
import tensorflow as tf


#modele sentiment
best_modelesimplernnmodel.save(
    "best_modelesimplernn.keras",
    include_optimizer=False
)

with open("tokenizer_sentiment.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

print(tf.__version__)

#modele francais

lstm_model.save(
    "lstmfrancais.h5",
    include_optimizer=False
)

with open("tokenizer_francais.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

print(tf.__version__)


#modele wolof
lstm_model.save(
    "lstmwolof.h5",
    include_optimizer=False
)

with open("tokenizer_wolof.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

print(tf.__version__)