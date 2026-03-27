/**
 * AI Medical Diagnosis System — Frontend JS
 * KKR GenAI Innovations | https://kkrgenaiinnovations.com/
 */

// ---- Elements ----
const dropZone        = document.getElementById("dropZone");
const fileInput       = document.getElementById("fileInput");
const previewContainer = document.getElementById("previewContainer");
const previewImage    = document.getElementById("previewImage");
const previewFilename = document.getElementById("previewFilename");
const loadingOverlay  = document.getElementById("loadingOverlay");
const resultsSection  = document.getElementById("resultsSection");

let selectedFile = null;

// ---- Drag & Drop ----
dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("drag-over");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("drag-over");
});

dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("drag-over");
  const file = e.dataTransfer.files[0];
  if (file) handleFileSelected(file);
});

// ---- File Input ----
fileInput.addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (file) handleFileSelected(file);
});

// ---- Handle selection ----
function handleFileSelected(file) {
  if (!file.type.startsWith("image/")) {
    alert("Please select an image file (JPG, PNG, etc.)");
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    alert("File is too large. Maximum size is 10 MB.");
    return;
  }

  selectedFile = file;

  // Show preview
  const reader = new FileReader();
  reader.onload = (e) => {
    previewImage.src = e.target.result;
    previewFilename.textContent = `Selected: ${file.name} (${(file.size/1024).toFixed(1)} KB)`;
    dropZone.style.display = "none";
    previewContainer.style.display = "block";
    resultsSection.style.display   = "none";
  };
  reader.readAsDataURL(file);
}

// ---- Clear ----
function clearImage() {
  selectedFile = null;
  fileInput.value = "";
  previewImage.src = "";
  previewContainer.style.display  = "none";
  dropZone.style.display          = "flex";
  resultsSection.style.display    = "none";
  loadingOverlay.style.display    = "none";
}

// ---- Analyse ----
async function analyseImage() {
  if (!selectedFile) {
    alert("Please select an image first.");
    return;
  }

  // Show loading
  previewContainer.style.display = "none";
  loadingOverlay.style.display   = "block";
  resultsSection.style.display   = "none";

  const formData = new FormData();
  formData.append("file", selectedFile);

  try {
    const response = await fetch("/predict", {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      const err = await response.json();
      throw new Error(err.error || "Server error");
    }

    const data = await response.json();
    displayResults(data);

  } catch (err) {
    loadingOverlay.style.display   = "none";
    previewContainer.style.display = "block";
    alert(`Error: ${err.message}\n\nMake sure the Flask server is running and the model is trained.`);
  }
}

// ---- Display Results ----
function displayResults(data) {
  loadingOverlay.style.display = "none";

  const isPneumonia = data.prediction !== "NORMAL";

  // --- Verdict banner ---
  const verdictBanner   = document.getElementById("verdictBanner");
  const verdictIcon     = document.getElementById("verdictIcon");
  const verdictTitle    = document.getElementById("verdictTitle");
  const verdictSubtitle = document.getElementById("verdictSubtitle");
  const confidenceBadge = document.getElementById("confidenceBadge");

  verdictBanner.className = "verdict-banner " + (isPneumonia ? "pneumonia" : "normal");
  verdictIcon.textContent = isPneumonia ? "⚠️" : "✅";
  verdictTitle.textContent = `Diagnosis: ${data.prediction}`;
  verdictTitle.style.color = isPneumonia ? "#dc2626" : "#059669";

  verdictSubtitle.textContent = isPneumonia
    ? "Possible pneumonia detected. Please consult a qualified doctor immediately."
    : "No signs of pneumonia detected. Always verify with a medical professional.";

  confidenceBadge.textContent = `${data.confidence}%`;

  // --- Probability bars ---
  const probBarsEl = document.getElementById("probBars");
  probBarsEl.innerHTML = "<h4>Class Probabilities</h4>";

  for (const [className, prob] of Object.entries(data.probabilities)) {
    const cssClass = className.toLowerCase() === "normal" ? "normal" : "pneumonia";
    probBarsEl.innerHTML += `
      <div class="prob-item">
        <div class="prob-label">
          <span>${className}</span>
          <span>${prob.toFixed(1)}%</span>
        </div>
        <div class="prob-bar-bg">
          <div class="prob-bar-fill ${cssClass}" style="width: ${prob}%"></div>
        </div>
      </div>
    `;
  }

  // --- Images ---
  document.getElementById("originalImg").src = `data:image/png;base64,${data.original_b64}`;
  document.getElementById("gradcamImg").src   = `data:image/png;base64,${data.gradcam_b64}`;

  // --- Show results ---
  resultsSection.style.display = "block";
  resultsSection.scrollIntoView({ behavior: "smooth" });
}
