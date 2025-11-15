import librosa
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense
from IPython.display import Audio

# guardamos archivo a subir
uploaded = "split.wav"

# obtenemos nombre del archivo
print("Archivo subido:", audio_path)

# cargar audio a 16kHz
signal, sr = librosa.load(audio_path, sr=16000) 
signal = signal / np.max(np.abs(signal))
print("Duración:", len(signal)/sr, "sec.")

plt.plot(signal[:2000])
plt.title("Señal de audio (primeras 2000 muestras)")
plt.show()

# longitud de secuencia: 200 muestras
seq_len = 200

x = []
y = []

# iteramos la señal y generamos arreglos cada 200 muestras
for i in range(len(signal) - seq_len):
  x.append(signal[i:i + seq_len]) 
  y.append(signal[i + seq_len])

# formateamos a numpy
x = np.array(x)
y = np.array(y) 

# reformamos al formato necesario para la RNN (muestras, saltos, caracteristicas)
x = x.reshape((x.shape[0], seq_len, 1))

print("forma de x", x.shape)
print("forma de y", y.shape)

# Modelo
model = Sequential()

# RNN Layer
model.add(SimpleRNN(64, activation='tanh', input_shape=(seq_len, 1)))
# Output Layer
model.add(Dense(1))

model.compile(optimizer='adam', loss='mse')
model.summary()

history = model.fit(
    x, y,
    epochs=5,
    batch_size=64,
    validation_split=0.1
)

plt.plot(history.history['loss'], label='entrenamiento')
plt.plot(history.history['val_loss'], label='validación')
plt.legend()
plt.title("Pérdida del entrenamiento")
plt.show()

# cualquier indice válido
idx = 2000
input_seq = x[idx].reshape(1, seq_len, 1)
pred = model.predict(input_seq)

print("predicción:", pred[0][0])
print("real:", y[idx])

# numero de muestras a generar (16kHz * 10s = 160k) 
gen_samples = 16000 * 10

# iniciamos con cualquier secuencia del dataset
seed = x[1000].reshape(1, seq_len, 1)

generated = []

current_seq = seed.copy()

print("Generando", gen_samples, "muestras (~10 sec)...")

for i in range(gen_samples):
  # predecimos la siguiente muestra
  next_sample = model.predict(current_seq, verbose=0)[0][0]
  generated.append(next_sample)

  # shifteo: quitamos la primera muestra y agrenamos la nueva
  new_seq = np.append(current_seq[:, 1:, :], [[[next_sample]]], axis=1)
  current_seq = new_seq

generated = np.array(generated)

print("Señal de audio generada. forma:", generated.shape)
plt.plot(generated[:2000])
plt.title("Señal de audio generada (primeras 2000 muestras)")
plt.show()