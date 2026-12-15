import { jsPDF } from "jspdf";

export interface ReportPredictionData {
  prob: number;
  pred_label: string;
  pred_idx: number;
  confidence: number;
  hemithorax: string;
  zone: string;
  y_peak: number;
  x_peak: number;
  salient_pct: number;
  diag_reason: string;
  saliency_reason: string;
  triage_reason: string;
  ground_truth?: string;
  images: {
    original: string;
    heatmap: string;
    overlay: string;
  };
}

export interface ReportPatientInfo {
  patientName: string;
  patientId?: string;
  notes?: string;
}

/**
 * Standard PDF Type1 fonts (Helvetica) use WinAnsiEncoding and cannot render
 * Greek letters or math symbols like τ, ≈, × cleanly. Normalize them to ASCII/Latin-1.
 */
function sanitizePdfText(text: string): string {
  return text
    .replace(/τ/g, "tau")
    .replace(/≈/g, "~")
    .replace(/×/g, "x")
    .replace(/≥/g, ">=")
    .replace(/≤/g, "<=")
    .replace(/→/g, "->")
    .replace(/•/g, "-")
    .replace(/[“”]/g, '"')
    .replace(/[‘’]/g, "'");
}

function toPngDataUrl(base64OrDataUrl: string): string {
  if (base64OrDataUrl.startsWith("data:image/")) {
    return base64OrDataUrl;
  }
  return `data:image/png;base64,${base64OrDataUrl}`;
}

export function generateDiagnosticReportPdf(
  result: ReportPredictionData,
  patient: ReportPatientInfo,
  fileName: string | null
): void {
  const doc = new jsPDF({
    orientation: "portrait",
    unit: "mm",
    format: "a4",
  });

  const pageWidth = doc.internal.pageSize.getWidth(); // 210mm
  const pageHeight = doc.internal.pageSize.getHeight(); // 297mm
  const margin = 15;
  const contentWidth = pageWidth - margin * 2; // 180mm
  const isPneumonia = result.pred_label === "PNEUMONIA";

  const now = new Date();
  const dateStr = now.toLocaleDateString("en-US", {
    year: "numeric",
    month: "short",
    day: "2-digit",
  });
  const timeStr = now.toLocaleTimeString("en-US", {
    hour: "2-digit",
    minute: "2-digit",
  });
  const reportId = `PNM-${now.getFullYear()}${String(now.getMonth() + 1).padStart(2, "0")}${String(
    now.getDate()
  ).padStart(2, "0")}-${String(now.getHours()).padStart(2, "0")}${String(now.getMinutes()).padStart(2, "0")}`;

  let y = 0;

  const ensureSpace = (neededMm: number) => {
    if (y + neededMm > pageHeight - 18) {
      doc.addPage();
      y = 16;
    }
  };

  // =========================================================================
  // 1. HEADER BANNER
  // =========================================================================
  doc.setFillColor(10, 18, 36); // Deep clinical navy
  doc.rect(0, 0, pageWidth, 28, "F");

  // Top cyan accent strip
  doc.setFillColor(6, 182, 212);
  doc.rect(0, 0, pageWidth, 2.2, "F");

  doc.setTextColor(255, 255, 255);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(18);
  doc.text("PNEUMORA", margin, 13);

  doc.setFont("helvetica", "normal");
  doc.setFontSize(9);
  doc.setTextColor(148, 163, 184);
  doc.text("Thoracic Radiology AI & Explainable Diagnosis Report (Grad-CAM)", margin, 19.5);

  // Right-aligned report metadata
  doc.setFont("helvetica", "bold");
  doc.setFontSize(8.5);
  doc.setTextColor(34, 211, 238);
  doc.text(`REPORT ID: ${reportId}`, pageWidth - margin, 11.5, { align: "right" });

  doc.setFont("helvetica", "normal");
  doc.setFontSize(8);
  doc.setTextColor(203, 213, 225);
  doc.text(`Generated: ${dateStr} at ${timeStr}`, pageWidth - margin, 16.5, { align: "right" });
  doc.text("Model: EfficientNetB0 (Fine-Tuned)", pageWidth - margin, 21.2, { align: "right" });

  y = 35;

  // =========================================================================
  // 2. PATIENT & EXAMINATION DETAILS
  // =========================================================================
  doc.setFillColor(248, 250, 252);
  doc.setDrawColor(226, 232, 240);
  doc.roundedRect(margin, y, contentWidth, 26, 2.5, 2.5, "FD");

  const col1X = margin + 4;
  const col2X = margin + contentWidth / 2 + 4;

  doc.setFont("helvetica", "bold");
  doc.setFontSize(7.5);
  doc.setTextColor(100, 116, 139);
  doc.text("PATIENT NAME", col1X, y + 6);
  doc.text("EXAMINATION / SOURCE FILE", col2X, y + 6);

  doc.setFont("helvetica", "bold");
  doc.setFontSize(11);
  doc.setTextColor(15, 23, 42);
  doc.text(sanitizePdfText(patient.patientName.trim()), col1X, y + 12);

  doc.setFont("helvetica", "normal");
  doc.setFontSize(9.5);
  const examLabel = sanitizePdfText(fileName || "Uploaded Chest Radiograph");
  const truncatedExam = examLabel.length > 42 ? `${examLabel.slice(0, 39)}...` : examLabel;
  doc.text(truncatedExam, col2X, y + 12);

  doc.setFont("helvetica", "bold");
  doc.setFontSize(7.5);
  doc.setTextColor(100, 116, 139);
  doc.text(patient.patientId ? "PATIENT ID / MRN" : "MODALITY", col1X, y + 18.5);
  doc.text(result.ground_truth ? "REFERENCE GROUND TRUTH" : "DECISION THRESHOLD", col2X, y + 18.5);

  doc.setFont("helvetica", "normal");
  doc.setFontSize(9);
  doc.setTextColor(51, 65, 85);
  doc.text(
    patient.patientId ? sanitizePdfText(patient.patientId.trim()) : "Frontal Chest X-Ray (PA / AP)",
    col1X,
    y + 23.2
  );
  doc.text(
    result.ground_truth ? sanitizePdfText(result.ground_truth) : "tau = 0.50 (Standard)",
    col2X,
    y + 23.2
  );

  y += 32;

  // =========================================================================
  // 3. PRIMARY DIAGNOSTIC SUMMARY & KPI CARDS
  // =========================================================================
  if (isPneumonia) {
    doc.setFillColor(254, 242, 242);
    doc.setDrawColor(252, 165, 165);
  } else {
    doc.setFillColor(236, 253, 245);
    doc.setDrawColor(110, 231, 183);
  }
  doc.roundedRect(margin, y, contentWidth, 16, 2.5, 2.5, "FD");

  // Left accent bar inside banner
  if (isPneumonia) {
    doc.setFillColor(225, 29, 72);
  } else {
    doc.setFillColor(16, 185, 129);
  }
  doc.rect(margin, y, 2.5, 16, "F");

  doc.setFont("helvetica", "bold");
  doc.setFontSize(8);
  doc.setTextColor(isPneumonia ? 190 : 4, isPneumonia ? 18 : 120, isPneumonia ? 60 : 87);
  doc.text("AI DIAGNOSTIC IMPRESSION", margin + 6, y + 5.8);

  doc.setFontSize(13);
  doc.setTextColor(15, 23, 42);
  doc.text(
    isPneumonia
      ? "POSITIVE: Pneumonia Indicated (Pulmonary Opacity Detected)"
      : "NEGATIVE: Normal Chest Radiograph (Clear Lung Fields)",
    margin + 6,
    y + 12.2
  );

  y += 20;

  // 4 KPI Cards
  const gap = 4;
  const kpiWidth = (contentWidth - gap * 3) / 4;
  const kpis = [
    {
      label: "CLASSIFICATION",
      value: result.pred_label,
      sub: isPneumonia ? "Abnormal" : "Healthy",
      accent: isPneumonia ? [225, 29, 72] : [16, 185, 129],
    },
    {
      label: "CONFIDENCE",
      value: `${result.confidence.toFixed(1)}%`,
      sub: "Model Certainty",
      accent: [6, 182, 212],
    },
    {
      label: "PNEUMONIA PROB.",
      value: `${(result.prob * 100).toFixed(2)}%`,
      sub: "Cutoff: 50.0%",
      accent: [51, 65, 85],
    },
    {
      label: "SALIENT REGION",
      value: `${result.salient_pct.toFixed(1)}%`,
      sub: "Thoracic Field",
      accent: [14, 116, 144],
    },
  ];

  kpis.forEach((kpi, idx) => {
    const kx = margin + idx * (kpiWidth + gap);
    doc.setFillColor(255, 255, 255);
    doc.setDrawColor(226, 232, 240);
    doc.roundedRect(kx, y, kpiWidth, 20, 2, 2, "FD");

    doc.setFont("helvetica", "bold");
    doc.setFontSize(7);
    doc.setTextColor(100, 116, 139);
    doc.text(kpi.label, kx + 3.5, y + 5.5);

    doc.setFontSize(12);
    doc.setTextColor(kpi.accent[0], kpi.accent[1], kpi.accent[2]);
    doc.text(kpi.value, kx + 3.5, y + 12.5);

    doc.setFont("helvetica", "normal");
    doc.setFontSize(7.5);
    doc.setTextColor(100, 116, 139);
    doc.text(kpi.sub, kx + 3.5, y + 17.5);
  });

  y += 26;

  // =========================================================================
  // 4. GRAD-CAM EXPLAINABILITY TRIPLET IMAGES
  // =========================================================================
  doc.setFont("helvetica", "bold");
  doc.setFontSize(10);
  doc.setTextColor(15, 23, 42);
  doc.text("EXPLAINABLE AI (GRAD-CAM) SALIENCY VISUALIZATION", margin, y);

  doc.setFont("helvetica", "normal");
  doc.setFontSize(8);
  doc.setTextColor(100, 116, 139);
  doc.text(
    "Target Layer: top_conv (7x7x1280) | Warmer regions (red/yellow) indicate highest diagnostic activation.",
    margin,
    y + 4.5
  );

  y += 8;

  const imgGap = 4.5;
  const imgBoxW = (contentWidth - imgGap * 2) / 3; // ~57mm
  const imgSize = imgBoxW - 4; // 53mm square

  const panels = [
    {
      title: "1. Original Radiograph",
      subtitle: "Input 224x224 RGB",
      src: toPngDataUrl(result.images.original),
    },
    {
      title: "2. Grad-CAM Heatmap",
      subtitle: "JET Saliency Activation",
      src: toPngDataUrl(result.images.heatmap),
    },
    {
      title: "3. Clinical Overlay",
      subtitle: "Alpha-Blended Evidence",
      src: toPngDataUrl(result.images.overlay),
    },
  ];

  panels.forEach((panel, idx) => {
    const px = margin + idx * (imgBoxW + imgGap);
    doc.setFillColor(15, 23, 42);
    doc.setDrawColor(203, 213, 225);
    doc.roundedRect(px, y, imgBoxW, imgSize + 13, 2, 2, "FD");

    try {
      doc.addImage(panel.src, "PNG", px + 2, y + 2, imgSize, imgSize);
    } catch {
      doc.setTextColor(255, 255, 255);
      doc.setFontSize(8);
      doc.text("Image unavailable", px + imgBoxW / 2, y + imgSize / 2, { align: "center" });
    }

    doc.setFont("helvetica", "bold");
    doc.setFontSize(8);
    doc.setTextColor(248, 250, 252);
    doc.text(panel.title, px + imgBoxW / 2, y + imgSize + 6.5, { align: "center" });

    doc.setFont("helvetica", "normal");
    doc.setFontSize(7);
    doc.setTextColor(148, 163, 184);
    doc.text(panel.subtitle, px + imgBoxW / 2, y + imgSize + 10.5, { align: "center" });
  });

  y += imgSize + 20;

  // =========================================================================
  // 5. CLINICAL EVIDENCE AUDIT & ANATOMICAL LOCALIZATION
  // =========================================================================
  ensureSpace(55);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(10);
  doc.setTextColor(15, 23, 42);
  doc.text("CLINICAL EVIDENCE AUDIT & ANATOMICAL LOCALIZATION", margin, y);
  y += 5;

  const auditItems = [
    {
      heading: `Anatomical Hotspot Peak: ${sanitizePdfText(result.hemithorax)} - ${sanitizePdfText(
        result.zone
      )} (Pixel [Y=${result.y_peak}, X=${result.x_peak}])`,
      body: sanitizePdfText(result.saliency_reason),
    },
    {
      heading: "Diagnostic Rationale",
      body: sanitizePdfText(result.diag_reason),
    },
    {
      heading: "Clinical Triage & Threshold Assessment",
      body: sanitizePdfText(result.triage_reason),
    },
  ];

  if (patient.notes && patient.notes.trim()) {
    auditItems.push({
      heading: "Clinician / Case Notes",
      body: sanitizePdfText(patient.notes.trim()),
    });
  }

  auditItems.forEach((item) => {
    const lines = doc.splitTextToSize(item.body, contentWidth - 8);
    const boxHeight = 8 + lines.length * 4.2 + 3;
    ensureSpace(boxHeight + 3);

    doc.setFillColor(248, 250, 252);
    doc.setDrawColor(226, 232, 240);
    doc.roundedRect(margin, y, contentWidth, boxHeight, 2, 2, "FD");

    doc.setFont("helvetica", "bold");
    doc.setFontSize(8.5);
    doc.setTextColor(14, 116, 144);
    doc.text(item.heading, margin + 4, y + 5.5);

    doc.setFont("helvetica", "normal");
    doc.setFontSize(8.3);
    doc.setTextColor(51, 65, 85);
    doc.text(lines, margin + 4, y + 10.2);

    y += boxHeight + 3;
  });

  // =========================================================================
  // 6. CLINICAL PROTOCOL RECOMMENDATIONS
  // =========================================================================
  const protocolSteps = isPneumonia
    ? [
        [
          "Oxygen & Airway Support",
          "Maintain SpO2 > 94% with humidified nasal cannula if dyspnea or hypoxia is observed.",
        ],
        [
          "Targeted Antimicrobial Therapy",
          "Correlate with CRP / Procalcitonin and sputum culture before initiating empiric antibiotics.",
        ],
        [
          "Radiology Second-Look",
          "Correlate Grad-CAM saliency hotspot with lateral chest radiograph and clinical auscultation.",
        ],
        [
          "Serial Follow-Up Scan",
          "Re-evaluate in 48-72 hours (or per clinical course) to monitor infiltrate resolution.",
        ],
      ]
    : [
        [
          "Clinical Correlation",
          "Confirm absence of fever, productive cough, or focal crackles alongside normal radiograph.",
        ],
        [
          "Radiology Verification",
          "Review costophrenic angles and retrocardiac zones to rule out subtle early infiltrates.",
        ],
        [
          "Supportive Care",
          "If symptomatic despite clear imaging, consider viral URI workup or outpatient follow-up.",
        ],
        [
          "Follow-Up If Symptoms Persist",
          "Repeat chest imaging if respiratory symptoms worsen over the next 48-72 hours.",
        ],
      ];

  ensureSpace(34);
  y += 2;
  doc.setFont("helvetica", "bold");
  doc.setFontSize(10);
  doc.setTextColor(15, 23, 42);
  doc.text("RECOMMENDED CLINICAL PROTOCOL", margin, y);
  y += 4.5;

  const protoColW = (contentWidth - 4) / 2;
  protocolSteps.forEach(([title, desc], idx) => {
    const col = idx % 2;
    const row = Math.floor(idx / 2);
    const px = margin + col * (protoColW + 4);
    const py = y + row * 15;

    doc.setFillColor(255, 255, 255);
    doc.setDrawColor(226, 232, 240);
    doc.roundedRect(px, py, protoColW, 13, 1.5, 1.5, "FD");

    doc.setFont("helvetica", "bold");
    doc.setFontSize(8);
    doc.setTextColor(15, 23, 42);
    doc.text(`${idx + 1}. ${title}`, px + 3, py + 4.8);

    doc.setFont("helvetica", "normal");
    doc.setFontSize(7.2);
    doc.setTextColor(71, 85, 105);
    const wrapped = doc.splitTextToSize(desc, protoColW - 6);
    doc.text(wrapped.slice(0, 2), px + 3, py + 8.8);
  });

  // =========================================================================
  // 7. FOOTER & CLINICAL DISCLAIMER (ON EVERY PAGE)
  // =========================================================================
  const totalPages = doc.getNumberOfPages();
  for (let p = 1; p <= totalPages; p++) {
    doc.setPage(p);
    const footerY = pageHeight - 15;

    doc.setDrawColor(226, 232, 240);
    doc.line(margin, footerY - 2, pageWidth - margin, footerY - 2);

    doc.setFont("helvetica", "bold");
    doc.setFontSize(6.8);
    doc.setTextColor(180, 83, 9);
    doc.text(
      "CLINICAL DISCLAIMER: Educational/research AI decision-support prototype. NOT a certified medical device or substitute for licensed physician diagnosis.",
      margin,
      footerY + 2
    );

    doc.setFont("helvetica", "normal");
    doc.setFontSize(7);
    doc.setTextColor(100, 116, 139);
    doc.text(`Pneumora XAI Report | ${reportId}`, margin, footerY + 6.5);
    doc.text(`Page ${p} of ${totalPages}`, pageWidth - margin, footerY + 6.5, { align: "right" });
  }

  const safeName = patient.patientName
    .trim()
    .replace(/[^a-zA-Z0-9_-]+/g, "_")
    .replace(/^_+|_+$/g, "") || "Patient";
  doc.save(`Pneumora_Report_${safeName}_${now.toISOString().slice(0, 10)}.pdf`);
}
