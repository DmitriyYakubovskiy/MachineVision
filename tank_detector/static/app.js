const form = document.querySelector("#upload-form");
const input = document.querySelector("#screenshot");
const button = document.querySelector("#detect");
const image = document.querySelector("#image");
const picture = document.querySelector("#picture");
const empty = document.querySelector("#empty");
const overlay = document.querySelector("#overlay");
const message = document.querySelector("#message");
const modelStatus = document.querySelector("#model-status");
const modelChoice = document.querySelector("#model-choice");
const thresholdHint = document.querySelector("#threshold");
const maxBytes = 10 * 1024 * 1024;
const svgNamespace = "http://www.w3.org/2000/svg";
let previewUrl;
let selectedFile;

function showMessage(text, isError = false) {
  message.textContent = text;
  message.classList.toggle("error", isError);
}

async function updateModelStatus() {
  try {
    const response = await fetch("/api/status");
    if (!response.ok) throw new Error();
    const { models, thresholds } = await response.json();
    const name = form.elements.model.value;
    modelStatus.textContent = models[name] ? "Модель доступна" : "Нет весов модели";
    thresholdHint.textContent = `Порог уверенности ${Math.round(thresholds[name] * 100)}%`;
  } catch {
    thresholdHint.textContent = "";
    modelStatus.textContent = "Статус модели недоступен";
  }
}

modelChoice.addEventListener("change", () => {
  thresholdHint.textContent = "";
  overlay.replaceChildren();
  showMessage("");
  updateModelStatus();
});

input.addEventListener("change", async () => {
  selectedFile = undefined;
  button.disabled = true;
  overlay.replaceChildren();
  picture.hidden = true;
  empty.hidden = false;
  showMessage("");
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  image.removeAttribute("src");
  previewUrl = undefined;

  const file = input.files[0];
  if (!file) return;
  if (file.size > maxBytes) {
    showMessage("Размер файла превышает 10 МБ.", true);
    return;
  }
  const url = URL.createObjectURL(file);
  previewUrl = url;
  image.src = url;
  try {
    await image.decode();
  } catch {
    if (url === previewUrl) showMessage("Не удалось открыть скриншот.", true);
    return;
  }
  if (url !== previewUrl) return;
  selectedFile = file;
  picture.hidden = false;
  empty.hidden = true;
  button.disabled = false;
});

function drawBoxes({ width, height, boxes }) {
  overlay.setAttribute("viewBox", `0 0 ${width} ${height}`);
  for (const { xyxy: [x1, y1, x2, y2] } of boxes) {
    const rect = document.createElementNS(svgNamespace, "rect");
    rect.setAttribute("x", x1);
    rect.setAttribute("y", y1);
    rect.setAttribute("width", x2 - x1);
    rect.setAttribute("height", y2 - y1);
    overlay.append(rect);
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!selectedFile || button.disabled) return;
  const model = form.elements.model.value;
  modelChoice.disabled = true;
  input.disabled = true;
  button.disabled = true;
  overlay.replaceChildren();
  showMessage("Скриншот обрабатывается…");

  try {
    const response = await fetch(`/api/detect?model=${encodeURIComponent(model)}`, {
      method: "POST", body: selectedFile,
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || "Ошибка сервиса.");
    drawBoxes(result);
    if (result.boxes.length) {
      const confidence = Math.max(...result.boxes.map((box) => box.confidence));
      showMessage(`Найдено: ${result.boxes.length}. Уверенность лучшей рамки: ${Math.round(confidence * 100)}%.`);
    } else {
      showMessage("Танк не найден.");
    }
  } catch (error) {
    showMessage(error.message || "Не удалось обработать скриншот.", true);
  } finally {
    modelChoice.disabled = false;
    input.disabled = false;
    button.disabled = false;
    await updateModelStatus();
  }
});

updateModelStatus();
