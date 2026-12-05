const input = document.getElementById("archivo");
const image = document.getElementById("vista");
const status = document.getElementById("estado");
const result = document.getElementById("resultado");
const labels = ["papel", "plastico", "metal"];
let model;

async function loadModel() {
  try {
    model = await tf.loadLayersModel("./modelo/model.json");
    input.disabled = false;
    status.textContent = "Modelo listo. Selecciona una imagen.";
  } catch (error) {
    status.textContent = "No se pudo cargar el modelo. Revisa web/modelo/model.json y los archivos .bin.";
    console.error(error);
  }
}

input.addEventListener("change", async () => {
  const file = input.files?.[0];
  if (!file) return;
  image.hidden = false;
  status.textContent = "Analizando imagen…";
  result.textContent = "";
  try {
    await new Promise((resolve, reject) => {
      image.onload = resolve;
      image.onerror = reject;
      image.src = URL.createObjectURL(file);
    });
    const scores = tf.tidy(() => {
      const tensor = tf.browser.fromPixels(image)
        .resizeBilinear([96, 96])
        .toFloat()
        .div(255)
        .expandDims(0);
      return model.predict(tensor);
    });
    const values = await scores.data();
    scores.dispose();
    const best = values.indexOf(Math.max(...values));
    result.textContent = `Predicción: ${labels[best]} — puntuación: ${(values[best] * 100).toFixed(2)} %`;
    status.textContent = `Imagen: ${file.name}`;
  } catch (error) {
    status.textContent = `No se pudo clasificar la imagen: ${error.message}`;
  }
});

loadModel();
