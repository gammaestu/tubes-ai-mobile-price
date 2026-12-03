/**
 * app.js
 * Controller Antarmuka Statis & Mesin Inferensi Pohon Keputusan Client-Side (Vanilla ES6)
 * Proyek: Klasifikasi Kelas Harga Smartphone Menggunakan Hybrid GA-Random Forest
 * Arsitektur: Offline Compute -> Static JSON Bridge (data_hasil.json)
 */

(() => {
  "use strict";

  // Metadata deskriptif untuk ke-20 fitur spesifikasi dataset Mobile Price Classification
  const FEATURE_META = {
    ram: { label: "Kapasitas RAM", unit: "MB", step: 1, isBinary: false },
    battery_power: { label: "Daya Baterai", unit: "mAh", step: 1, isBinary: false },
    px_width: { label: "Lebar Resolusi Layar", unit: "px", step: 1, isBinary: false },
    px_height: { label: "Tinggi Resolusi Layar", unit: "px", step: 1, isBinary: false },
    int_memory: { label: "Memori Internal", unit: "GB", step: 1, isBinary: false },
    mobile_wt: { label: "Berat Smartphone", unit: "g", step: 1, isBinary: false },
    clock_speed: { label: "Kecepatan Clock CPU", unit: "GHz", step: 0.1, isBinary: false },
    n_cores: { label: "Jumlah Inti Prosesor", unit: "Core", step: 1, isBinary: false },
    pc: { label: "Kamera Utama (Belakang)", unit: "MP", step: 1, isBinary: false },
    fc: { label: "Kamera Depan", unit: "MP", step: 1, isBinary: false },
    sc_h: { label: "Tinggi Fisik Layar", unit: "cm", step: 1, isBinary: false },
    sc_w: { label: "Lebar Fisik Layar", unit: "cm", step: 1, isBinary: false },
    m_dep: { label: "Ketebalan Bodi", unit: "cm", step: 0.1, isBinary: false },
    talk_time: { label: "Waktu Bicara Baterai", unit: "jam", step: 1, isBinary: false },
    blue: { label: "Konektivitas Bluetooth", unit: "", step: 1, isBinary: true },
    dual_sim: { label: "Dukungan Dual SIM", unit: "", step: 1, isBinary: true },
    four_g: { label: "Jaringan 4G LTE", unit: "", step: 1, isBinary: true },
    three_g: { label: "Jaringan 3G", unit: "", step: 1, isBinary: true },
    touch_screen: { label: "Layar Sentuh", unit: "", step: 1, isBinary: true },
    wifi: { label: "Konektivitas Wi-Fi", unit: "", step: 1, isBinary: true },
  };

  // Konfigurasi Preset Spesifikasi Kustom (Tab B)
  const CUSTOM_PRESETS = {
    low: {
      ram: 500,
      battery_power: 750,
      px_width: 650,
      px_height: 320,
      sc_h: 9,
      fc: 1,
      dual_sim: 0,
      blue: 0,
      three_g: 0,
    },
    medium: {
      ram: 1750,
      battery_power: 1200,
      px_width: 1200,
      px_height: 650,
      sc_h: 13,
      fc: 5,
      dual_sim: 1,
      blue: 1,
      three_g: 1,
    },
    flagship: {
      ram: 3800,
      battery_power: 1900,
      px_width: 1900,
      px_height: 1500,
      sc_h: 17,
      fc: 14,
      dual_sim: 1,
      blue: 1,
      three_g: 1,
    },
  };

  const NUMERIC_DISPLAY_ORDER = ["ram", "battery_power", "px_width", "px_height", "sc_h", "fc"];
  const BINARY_DISPLAY_ORDER = ["dual_sim", "blue", "three_g"];

  const DEFAULT_CLASS_LABELS = {
    0: "Low Cost",
    1: "Medium Cost",
    2: "High Cost",
    3: "Very High Cost",
  };

  // State aplikasi
  const state = {
    data: null,
    classViewMode: "comparison",
    selectedSampleIndex: 0,
    charts: {
      metrics: null,
      convergence: null,
      importance: null,
    },
  };

  // ============================================================================
  // UTILITAS PEMFORMATAN & HELPER DOM
  // ============================================================================
  const byId = (id) => document.getElementById(id);

  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatPct(decimalVal, digits = 2) {
    return `${(Number(decimalVal) * 100).toFixed(digits)}%`;
  }

  function formatSignedPctDelta(hybridVal, baseVal, digits = 2) {
    const diffPct = (Number(hybridVal) - Number(baseVal)) * 100;
    const sign = diffPct > 0 ? "+" : "";
    return `${sign}${diffPct.toFixed(digits)}%`;
  }

  function getClassLabel(classIdx, labelMap = DEFAULT_CLASS_LABELS) {
    return labelMap[String(classIdx)] || DEFAULT_CLASS_LABELS[classIdx] || `Kelas ${classIdx}`;
  }

  function formatFeatureValue(featName, rawValue) {
    const meta = FEATURE_META[featName];
    if (!meta) return String(rawValue);
    if (meta.isBinary) {
      return Number(rawValue) === 1 ? "Ya (1)" : "Tidak (0)";
    }
    return meta.unit ? `${rawValue} ${meta.unit}` : String(rawValue);
  }

  // ============================================================================
  // 1. FETCH DATA & ERROR HANDLING (TERMASUK DETEKSI CORS FILE:///)
  // ============================================================================
  function showFetchErrorBanner(customReason = "") {
    const banner = byId("fetch-error-banner");
    if (!banner) return;
    banner.hidden = false;

    if (customReason) {
      const descEl = banner.querySelector(".fetch-alert__desc");
      if (descEl) {
        descEl.innerHTML = customReason;
      }
    }
  }

  async function fetchExperimentData() {
    const response = await fetch("./data_hasil.json", { cache: "no-store" });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status} saat memuat ./data_hasil.json`);
    }
    const json = await response.json();

    // Validasi apakah data_hasil.json sudah berisi hasil eksekusi 03_hybrid_ga_rf.py
    if (!json || !json.metadata || !json.baseline_rf || !json.hybrid_ga_rf) {
      const emptyErr = new Error("EMPTY_JSON_BRIDGE");
      emptyErr.isPlaceholder = true;
      throw emptyErr;
    }
    return json;
  }

  // ============================================================================
  // 2. RENDER HERO, KPI CARDS & TABEL METRIK
  // ============================================================================
  function renderHeroAndMeta(data) {
    const { metadata, hybrid_ga_rf: hyb } = data;
    const totalStr = Number(metadata.total_data || 2000).toLocaleString("id-ID");
    const trainStr = Number(metadata.train_size || 1600).toLocaleString("id-ID");
    const testStr = Number(metadata.test_size || 400).toLocaleString("id-ID");

    if (metadata.judul) {
      byId("meta-judul").textContent = metadata.judul;
    }
    byId("badge-total-data").textContent = `${totalStr} Data (${trainStr} Latih / ${testStr} Uji)`;
    byId("badge-reduksi-fitur").textContent =
      `${metadata.jumlah_fitur_awal} Fitur → ${hyb.jumlah_fitur} Fitur Terpilih (-${Number(hyb.reduksi_fitur_persen).toFixed(1)}%)`;
    byId("badge-kelas-harga").textContent = "4 Kelas Harga (0: Low – 3: Very High)";

    const gaParam = metadata.parameter_ga || {};
    byId("badge-param-ga").textContent =
      `Populasi ${gaParam.populasi ?? 20} • ${gaParam.generasi ?? 15} Generasi`;

    // Strip Parameter GA di Bagian 2
    byId("ga-param-pop").textContent = `${gaParam.populasi ?? 20} Kromosom`;
    byId("ga-param-gen").textContent = `${gaParam.generasi ?? 15} Generasi`;
    byId("ga-param-cx").textContent = `${Number(gaParam.crossover_rate ?? 0.8).toFixed(2)} (Two-Point)`;
    byId("ga-param-mut").textContent = `${Number(gaParam.mutation_rate ?? 0.1).toFixed(2)} (Bit-Flip)`;

    const history = data.ga_history || [];
    if (history.length > 0) {
      const lastGen = history[history.length - 1];
      byId("ga-final-fitness").textContent = Number(lastGen.best_fitness).toFixed(4);
    }
  }

  function applyDeltaBadgeStyle(el, diffVal, invertGood = false) {
    el.classList.remove("delta-badge--positive", "delta-badge--negative", "delta-badge--neutral");
    const eps = 1e-6;
    if (Math.abs(diffVal) <= eps) {
      el.classList.add("delta-badge--neutral");
      return;
    }
    const isGood = invertGood ? diffVal < 0 : diffVal > 0;
    el.classList.add(isGood ? "delta-badge--positive" : "delta-badge--negative");
  }

  function renderKpiCards(data) {
    const { baseline_rf: base, hybrid_ga_rf: hyb, metadata } = data;

    // KPI 1: Akurasi Uji
    const accDiff = hyb.accuracy - base.accuracy;
    byId("kpi-acc-value").textContent = formatPct(hyb.accuracy);
    const accDeltaEl = byId("kpi-acc-delta");
    accDeltaEl.textContent = `${formatSignedPctDelta(hyb.accuracy, base.accuracy)} vs Baseline`;
    applyDeltaBadgeStyle(accDeltaEl, accDiff);
    byId("kpi-acc-sub").textContent =
      `Baseline RF: ${formatPct(base.accuracy)} • 5-Fold CV: ${formatPct(hyb.cv_accuracy)}`;

    // KPI 2: Macro F1-Score
    const f1Diff = hyb.macro_f1 - base.macro_f1;
    byId("kpi-f1-value").textContent = formatPct(hyb.macro_f1);
    const f1DeltaEl = byId("kpi-f1-delta");
    f1DeltaEl.textContent = `${formatSignedPctDelta(hyb.macro_f1, base.macro_f1)} vs Baseline`;
    applyDeltaBadgeStyle(f1DeltaEl, f1Diff);
    byId("kpi-f1-sub").textContent =
      `Precision: ${formatPct(hyb.macro_precision)} • Recall: ${formatPct(hyb.macro_recall)}`;

    // KPI 3: Jumlah Fitur Terpilih
    const initialFeat = metadata.jumlah_fitur_awal || 20;
    const eliminatedCount = initialFeat - hyb.jumlah_fitur;
    byId("kpi-feat-value").innerHTML =
      `${hyb.jumlah_fitur} <span class="kpi-card__unit">/ ${initialFeat} Fitur</span>`;
    byId("kpi-feat-reduction").textContent = `Reduksi ${Number(hyb.reduksi_fitur_persen).toFixed(1)}%`;
    byId("kpi-feat-sub").textContent =
      `${eliminatedCount} fitur spesifikasi redundan berhasil dieliminasi`;

    // KPI 4: Waktu Komputasi Pelatihan
    const timeDiff = hyb.training_time_sec - base.training_time_sec;
    byId("kpi-time-value").innerHTML =
      `${Number(hyb.training_time_sec).toFixed(4)} <span class="kpi-card__unit">detik</span>`;
    const timeDeltaEl = byId("kpi-time-delta");
    const timeSign = timeDiff > 0 ? "+" : "";
    timeDeltaEl.textContent = `${timeSign}${timeDiff.toFixed(4)} dtk`;
    applyDeltaBadgeStyle(timeDeltaEl, timeDiff, true);
    byId("kpi-time-sub").textContent =
      `Baseline RF (20 Fitur): ${Number(base.training_time_sec).toFixed(4)} detik`;
  }

  function renderMainComparisonTable(data) {
    const { baseline_rf: base, hybrid_ga_rf: hyb } = data;
    const tbody = byId("tbody-komparasi-utama");

    const featDiff = hyb.jumlah_fitur - base.jumlah_fitur;
    const rows = [
      {
        name: "Jumlah Fitur Digunakan",
        baseStr: `${base.jumlah_fitur} fitur`,
        hybStr: `${hyb.jumlah_fitur} fitur`,
        deltaStr: `${featDiff > 0 ? "+" : ""}${featDiff} fitur (-${Number(hyb.reduksi_fitur_persen).toFixed(1)}%)`,
        badgeClass: featDiff < 0 ? "delta-badge--positive" : "delta-badge--neutral",
      },
      {
        name: "5-Fold CV Accuracy (Train)",
        baseStr: formatPct(base.cv_accuracy),
        hybStr: formatPct(hyb.cv_accuracy),
        deltaStr: formatSignedPctDelta(hyb.cv_accuracy, base.cv_accuracy),
        badgeClass:
          hyb.cv_accuracy > base.cv_accuracy + 1e-6
            ? "delta-badge--positive"
            : hyb.cv_accuracy < base.cv_accuracy - 1e-6
              ? "delta-badge--negative"
              : "delta-badge--neutral",
      },
      {
        name: "Test Accuracy (400 Sampel)",
        baseStr: formatPct(base.accuracy),
        hybStr: formatPct(hyb.accuracy),
        deltaStr: formatSignedPctDelta(hyb.accuracy, base.accuracy),
        badgeClass:
          hyb.accuracy > base.accuracy + 1e-6
            ? "delta-badge--positive"
            : hyb.accuracy < base.accuracy - 1e-6
              ? "delta-badge--negative"
              : "delta-badge--neutral",
      },
      {
        name: "Macro Precision",
        baseStr: formatPct(base.macro_precision),
        hybStr: formatPct(hyb.macro_precision),
        deltaStr: formatSignedPctDelta(hyb.macro_precision, base.macro_precision),
        badgeClass:
          hyb.macro_precision > base.macro_precision + 1e-6
            ? "delta-badge--positive"
            : hyb.macro_precision < base.macro_precision - 1e-6
              ? "delta-badge--negative"
              : "delta-badge--neutral",
      },
      {
        name: "Macro Recall",
        baseStr: formatPct(base.macro_recall),
        hybStr: formatPct(hyb.macro_recall),
        deltaStr: formatSignedPctDelta(hyb.macro_recall, base.macro_recall),
        badgeClass:
          hyb.macro_recall > base.macro_recall + 1e-6
            ? "delta-badge--positive"
            : hyb.macro_recall < base.macro_recall - 1e-6
              ? "delta-badge--negative"
              : "delta-badge--neutral",
      },
      {
        name: "Macro F1-Score",
        baseStr: formatPct(base.macro_f1),
        hybStr: formatPct(hyb.macro_f1),
        deltaStr: formatSignedPctDelta(hyb.macro_f1, base.macro_f1),
        badgeClass:
          hyb.macro_f1 > base.macro_f1 + 1e-6
            ? "delta-badge--positive"
            : hyb.macro_f1 < base.macro_f1 - 1e-6
              ? "delta-badge--negative"
              : "delta-badge--neutral",
      },
      {
        name: "Waktu Pelatihan Model (fit)",
        baseStr: `${Number(base.training_time_sec).toFixed(4)} dtk`,
        hybStr: `${Number(hyb.training_time_sec).toFixed(4)} dtk`,
        deltaStr: `${hyb.training_time_sec - base.training_time_sec > 0 ? "+" : ""}${(
          hyb.training_time_sec - base.training_time_sec
        ).toFixed(4)} dtk`,
        badgeClass:
          hyb.training_time_sec <= base.training_time_sec
            ? "delta-badge--positive"
            : "delta-badge--neutral",
      },
    ];

    tbody.innerHTML = rows
      .map(
        (r) => `
        <tr>
          <td><strong>${escapeHtml(r.name)}</strong></td>
          <td class="num-cell">${escapeHtml(r.baseStr)}</td>
          <td class="num-cell highlight-col">${escapeHtml(r.hybStr)}</td>
          <td class="text-right"><span class="delta-badge ${r.badgeClass}">${escapeHtml(r.deltaStr)}</span></td>
        </tr>
      `
      )
      .join("");
  }

  function renderPerClassMetricsTable() {
    if (!state.data) return;
    const { baseline_rf: base, hybrid_ga_rf: hyb } = state.data;
    const mode = state.classViewMode;
    const thead = byId("thead-per-kelas");
    const tbody = byId("tbody-per-kelas");

    const baseList = base.per_class_metrics || [];
    const hybList = hyb.per_class_metrics || [];

    if (mode === "comparison") {
      thead.innerHTML = `
        <tr>
          <th>Kelas</th>
          <th>Segmen Harga</th>
          <th class="text-right">Precision (Baseline &rarr; Hybrid)</th>
          <th class="text-right">Recall (Baseline &rarr; Hybrid)</th>
          <th class="text-right">F1-Score (Baseline &rarr; Hybrid)</th>
          <th class="text-right">Support</th>
        </tr>
      `;

      tbody.innerHTML = hybList
        .map((hRow, idx) => {
          const bRow = baseList[idx] || hRow;
          const f1Diff = hRow.f1 - bRow.f1;
          const diffBadge =
            Math.abs(f1Diff) > 1e-6
              ? `<span class="delta-badge ${f1Diff > 0 ? "delta-badge--positive" : "delta-badge--negative"}">${formatSignedPctDelta(hRow.f1, bRow.f1, 1)}</span>`
              : "";

          return `
            <tr>
              <td><span class="class-pill class-pill--${hRow.kelas}">Kelas ${hRow.kelas}</span></td>
              <td><strong>${escapeHtml(hRow.label)}</strong></td>
              <td class="num-cell">${formatPct(bRow.precision)} &rarr; <strong>${formatPct(hRow.precision)}</strong></td>
              <td class="num-cell">${formatPct(bRow.recall)} &rarr; <strong>${formatPct(hRow.recall)}</strong></td>
              <td class="num-cell">${formatPct(bRow.f1)} &rarr; <strong>${formatPct(hRow.f1)}</strong> ${diffBadge}</td>
              <td class="num-cell">${hRow.support}</td>
            </tr>
          `;
        })
        .join("");
    } else {
      const targetList = mode === "baseline" ? baseList : hybList;
      thead.innerHTML = `
        <tr>
          <th>Kelas</th>
          <th>Segmen Harga</th>
          <th class="text-right">Precision</th>
          <th class="text-right">Recall</th>
          <th class="text-right">F1-Score</th>
          <th class="text-right">Support</th>
        </tr>
      `;

      tbody.innerHTML = targetList
        .map(
          (row) => `
          <tr>
            <td><span class="class-pill class-pill--${row.kelas}">Kelas ${row.kelas}</span></td>
            <td><strong>${escapeHtml(row.label)}</strong></td>
            <td class="num-cell">${formatPct(row.precision)}</td>
            <td class="num-cell">${formatPct(row.recall)}</td>
            <td class="num-cell highlight-col">${formatPct(row.f1)}</td>
            <td class="num-cell">${row.support}</td>
          </tr>
        `
        )
        .join("");
    }
  }

  // ============================================================================
  // 3. RENDER GRAFIK INTERAKTIF CHART.JS
  // ============================================================================
  function renderAllCharts(data) {
    if (typeof window.Chart === "undefined") {
      document.querySelectorAll(".chart-wrapper").forEach((wrap) => {
        wrap.innerHTML = `<p class="table-placeholder">Pustaka Chart.js dari CDN belum termuat (periksa koneksi internet untuk visualisasi kanvas interaktif).</p>`;
      });
      return;
    }

    Chart.defaults.font.family = '"Plus Jakarta Sans", "Segoe UI", system-ui, sans-serif';
    Chart.defaults.color = "#334155";

    renderMetricsBarChart(data);
    renderGaConvergenceChart(data);
    renderFeatureImportanceChart(data);
  }

  function renderMetricsBarChart(data) {
    const { baseline_rf: base, hybrid_ga_rf: hyb } = data;
    const ctx = byId("chart-komparasi-metrik");
    if (!ctx) return;

    if (state.charts.metrics) state.charts.metrics.destroy();

    const labels = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1-Score"];
    const baseValues = [
      base.accuracy * 100,
      base.macro_precision * 100,
      base.macro_recall * 100,
      base.macro_f1 * 100,
    ];
    const hybValues = [
      hyb.accuracy * 100,
      hyb.macro_precision * 100,
      hyb.macro_recall * 100,
      hyb.macro_f1 * 100,
    ];

    const lowestVal = Math.min(...baseValues, ...hybValues);
    const yMin = Math.max(0, Math.floor(lowestVal - 8));

    state.charts.metrics = new Chart(ctx, {
      type: "bar",
      data: {
        labels,
        datasets: [
          {
            label: `Baseline RF (${base.jumlah_fitur} Fitur)`,
            data: baseValues,
            backgroundColor: "rgba(100, 116, 139, 0.78)",
            borderColor: "#475569",
            borderWidth: 1,
            borderRadius: 6,
          },
          {
            label: `Hybrid GA-RF (${hyb.jumlah_fitur} Fitur)`,
            data: hybValues,
            backgroundColor: "rgba(37, 99, 235, 0.88)",
            borderColor: "#1d4ed8",
            borderWidth: 1,
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: "top" },
          tooltip: {
            callbacks: {
              label: (item) => `${item.dataset.label}: ${item.parsed.y.toFixed(2)}%`,
            },
          },
        },
        scales: {
          y: {
            min: yMin,
            max: 100,
            ticks: {
              callback: (v) => `${v}%`,
            },
            grid: { color: "rgba(203, 213, 225, 0.45)" },
          },
          x: {
            grid: { display: false },
          },
        },
      },
    });
  }

  function renderGaConvergenceChart(data) {
    const history = data.ga_history || [];
    const ctx = byId("chart-ga-konvergensi");
    if (!ctx || history.length === 0) return;

    if (state.charts.convergence) state.charts.convergence.destroy();

    const labels = history.map((h) => `Gen ${h.generasi}`);
    const bestData = history.map((h) => h.best_fitness);
    const avgData = history.map((h) => h.avg_fitness);
    const numFeats = history.map((h) => h.best_num_features);

    state.charts.convergence = new Chart(ctx, {
      type: "line",
      data: {
        labels,
        datasets: [
          {
            label: "Best Fitness",
            data: bestData,
            borderColor: "#2563eb",
            backgroundColor: "rgba(37, 99, 235, 0.12)",
            borderWidth: 2.6,
            pointRadius: 4,
            pointHoverRadius: 6,
            fill: "+1",
            tension: 0.22,
          },
          {
            label: "Average Fitness",
            data: avgData,
            borderColor: "#10b981",
            backgroundColor: "rgba(16, 185, 129, 0.1)",
            borderDash: [6, 4],
            borderWidth: 2,
            pointRadius: 3.5,
            pointHoverRadius: 5,
            tension: 0.22,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: {
          legend: { position: "top" },
          tooltip: {
            callbacks: {
              label: (item) => `${item.dataset.label}: ${Number(item.parsed.y).toFixed(4)}`,
              afterBody: (items) => {
                const idx = items[0]?.dataIndex ?? 0;
                return `Jumlah Fitur Terbaik: ${numFeats[idx]} fitur`;
              },
            },
          },
        },
        scales: {
          y: {
            title: { display: true, text: "Skor Fitness" },
            grid: { color: "rgba(203, 213, 225, 0.45)" },
          },
          x: {
            grid: { display: false },
          },
        },
      },
    });
  }

  function renderFeatureImportanceChart(data) {
    const fiList = data.hybrid_ga_rf.feature_importance || [];
    const ctx = byId("chart-feature-importance");
    if (!ctx || fiList.length === 0) return;

    if (state.charts.importance) state.charts.importance.destroy();

    const labels = fiList.map((item) => item.fitur);
    const values = fiList.map((item) => Number(item.importance) * 100);
    const barColors = fiList.map((_, idx) =>
      idx === 0
        ? "rgba(37, 99, 235, 0.9)"
        : idx < 4
          ? "rgba(14, 165, 233, 0.85)"
          : "rgba(16, 185, 129, 0.78)"
    );

    state.charts.importance = new Chart(ctx, {
      type: "bar",
      data: {
        labels,
        datasets: [
          {
            label: "Gini Importance (%)",
            data: values,
            backgroundColor: barColors,
            borderColor: "#1e293b",
            borderWidth: 0.6,
            borderRadius: 5,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (item) =>
                `Kontribusi Importance: ${item.parsed.x.toFixed(2)}% (${(item.parsed.x / 100).toFixed(4)})`,
            },
          },
        },
        scales: {
          x: {
            beginAtZero: true,
            title: { display: true, text: "Kontribusi Gini Importance (%)" },
            ticks: { callback: (v) => `${v}%` },
            grid: { color: "rgba(203, 213, 225, 0.45)" },
          },
          y: {
            grid: { display: false },
          },
        },
      },
    });
  }

  // ============================================================================
  // 4. RENDER DAFTAR FITUR (PILLS) & CONFUSION MATRIX 4x4 INTERAKTIF
  // ============================================================================
  function renderFeatureSelectionPills(data) {
    const { hybrid_ga_rf: hyb } = data;
    const kept = hyb.fitur_terpilih || [];
    const dropped = hyb.fitur_dieliminasi || [];
    const fiMap = {};
    (hyb.feature_importance || []).forEach((entry) => {
      fiMap[entry.fitur] = entry.importance;
    });

    byId("count-fitur-terpilih").textContent = `${kept.length} Fitur`;
    byId("count-fitur-dieliminasi").textContent = `${dropped.length} Fitur`;

    // Urutkan fitur terpilih berdasarkan importance menurun agar informatif
    const sortedKept = [...kept].sort((a, b) => (fiMap[b] || 0) - (fiMap[a] || 0));

    byId("pills-fitur-terpilih").innerHTML = sortedKept
      .map((feat) => {
        const meta = FEATURE_META[feat];
        const impPct = fiMap[feat] !== undefined ? `${(fiMap[feat] * 100).toFixed(1)}%` : "";
        const tooltip = meta ? `${meta.label} (${feat})` : feat;
        return `
          <span class="feat-pill feat-pill--kept" title="${escapeHtml(tooltip)}">
            <span>&#10003; ${escapeHtml(feat)}</span>
            ${impPct ? `<span class="feat-pill__score">${impPct}</span>` : ""}
          </span>
        `;
      })
      .join("");

    byId("pills-fitur-dieliminasi").innerHTML =
      dropped.length > 0
        ? dropped
            .map((feat) => {
              const meta = FEATURE_META[feat];
              const tooltip = meta ? `${meta.label} (${feat}) — Dieliminasi oleh GA` : feat;
              return `<span class="feat-pill feat-pill--dropped" title="${escapeHtml(tooltip)}">${escapeHtml(feat)}</span>`;
            })
            .join("")
        : `<span class="text-muted">Tidak ada fitur yang dieliminasi.</span>`;
  }

  function buildConfusionMatrixHtml(matrix, labelMap, palette = "blue") {
    const maxCell = Math.max(1, ...matrix.flat());
    const shortHeaders = [0, 1, 2, 3].map(
      (c) => `${c}: ${escapeHtml(getClassLabel(c, labelMap))}`
    );

    const headerCells = shortHeaders.map((h) => `<th>Pred.<br>${h}</th>`).join("");
    let diagonalTotal = 0;
    let grandTotal = 0;

    const bodyRows = matrix
      .map((row, rIdx) => {
        const rowSum = row.reduce((acc, v) => acc + v, 0) || 1;
        grandTotal += row.reduce((acc, v) => acc + v, 0);
        diagonalTotal += row[rIdx] || 0;

        const cells = row
          .map((count, cIdx) => {
            const pctRow = ((count / rowSum) * 100).toFixed(1);
            const ratio = count / maxCell;
            const isDiag = rIdx === cIdx;

            let bgStyle = "#f8fafc";
            let textColor = "#0f172a";

            if (count > 0) {
              if (isDiag) {
                const alpha = (0.16 + 0.78 * ratio).toFixed(3);
                bgStyle =
                  palette === "emerald"
                    ? `rgba(5, 150, 105, ${alpha})`
                    : `rgba(37, 99, 235, ${alpha})`;
                textColor = ratio > 0.48 ? "#ffffff" : "#0f172a";
              } else {
                const errAlpha = Math.min(0.42, 0.09 + ratio * 0.95).toFixed(3);
                bgStyle = `rgba(239, 68, 68, ${errAlpha})`;
                textColor = "#7f1d1d";
              }
            } else {
              textColor = "#94a3b8";
            }

            const hoverTip = `Aktual: ${rIdx} (${getClassLabel(rIdx, labelMap)}) → Prediksi: ${cIdx} (${getClassLabel(cIdx, labelMap)}) | ${count} dari ${rowSum} sampel (${pctRow}%)`;

            return `
              <td class="cm-cell" style="background:${bgStyle};color:${textColor};" title="${escapeHtml(hoverTip)}">
                <span class="cm-cell__count">${count}</span>
                <span class="cm-cell__pct">${pctRow}%</span>
              </td>
            `;
          })
          .join("");

        return `
          <tr>
            <th class="cm-row-header">Aktual ${shortHeaders[rIdx]}</th>
            ${cells}
          </tr>
        `;
      })
      .join("");

    const html = `
      <table class="cm-table">
        <thead>
          <tr>
            <th class="cm-corner">Aktual &darr; / Pred &rarr;</th>
            ${headerCells}
          </tr>
        </thead>
        <tbody>
          ${bodyRows}
        </tbody>
      </table>
      <div class="cm-axis-caption">Sumbu Horizontal: Kelas Prediksi Model &bull; Sumbu Vertikal: Kelas Aktual</div>
    `;

    return { html, diagonalTotal, grandTotal };
  }

  function renderConfusionMatrices(data) {
    const labelMap = data.metadata.label_kelas || DEFAULT_CLASS_LABELS;
    const baseCm = data.baseline_rf.confusion_matrix || [];
    const hybCm = data.hybrid_ga_rf.confusion_matrix || [];

    const baseRender = buildConfusionMatrixHtml(baseCm, labelMap, "blue");
    byId("cm-grid-baseline").innerHTML = baseRender.html;
    byId("cm-subtitle-baseline").textContent =
      `Akurasi Uji: ${formatPct(data.baseline_rf.accuracy)} • Prediksi Tepat: ${baseRender.diagonalTotal} / ${baseRender.grandTotal}`;

    const hybRender = buildConfusionMatrixHtml(hybCm, labelMap, "emerald");
    byId("cm-grid-hybrid").innerHTML = hybRender.html;
    byId("cm-subtitle-hybrid").textContent =
      `Akurasi Uji: ${formatPct(data.hybrid_ga_rf.accuracy)} • Prediksi Tepat: ${hybRender.diagonalTotal} / ${hybRender.grandTotal}`;

    const diffCorrect = hybRender.diagonalTotal - baseRender.diagonalTotal;
    const diffSummary =
      diffCorrect > 0
        ? `Model <strong>Hybrid GA-RF</strong> mengklasifikasikan <strong>+${diffCorrect} sampel uji lebih tepat</strong> dibanding Baseline RF sekaligus memangkas ${20 - data.hybrid_ga_rf.jumlah_fitur} fitur.`
        : diffCorrect === 0
          ? `Model <strong>Hybrid GA-RF</strong> mencapai jumlah ketepatan prediksi yang setara (${hybRender.diagonalTotal}/${hybRender.grandTotal}) meskipun menggunakan lebih sedikit fitur.`
          : `Model <strong>Hybrid GA-RF</strong> hanya berselisih ${Math.abs(diffCorrect)} sampel dari Baseline RF dengan penghematan ${20 - data.hybrid_ga_rf.jumlah_fitur} fitur spesifikasi.`;

    byId("cm-insight-box").innerHTML =
      `<strong>Ringkasan Analisis Matriks:</strong> ${diffSummary} Kesalahan klasifikasi umumnya hanya terjadi antar kelas harga yang bersebelahan (misal batas <em>Low–Medium</em> atau <em>Medium–High</em>).`;
  }

  // ============================================================================
  // HELPER RENDER PROGRESS BAR PROBABILITAS 4 KELAS
  // ============================================================================
  function renderProbabilityBars(containerEl, probabilities, labelMap, highlightClass, options = {}) {
    if (!containerEl) return;
    const digits = options.digits ?? 2;

    containerEl.innerHTML = [0, 1, 2, 3]
      .map((clsIdx) => {
        const prob = Math.max(0, Math.min(1, Number(probabilities[clsIdx] || 0)));
        const pctWidth = (prob * 100).toFixed(2);
        const pctText = (prob * 100).toFixed(digits);
        const isWinner = clsIdx === highlightClass;
        const label = `Kelas ${clsIdx} — ${getClassLabel(clsIdx, labelMap)}`;
        const rowClass = isWinner
          ? `prob-row prob-row--winner prob-row--winner-${clsIdx}`
          : "prob-row";

        return `
          <div class="${rowClass}">
            <div class="prob-row__meta">
              <span class="prob-row__label-wrap">
                <span>${escapeHtml(label)}</span>
                ${isWinner ? `<span class="prob-winner-tag">&#9733; Pemenang</span>` : ""}
              </span>
              <span class="prob-row__pct">${pctText}%</span>
            </div>
            <div class="prob-track">
              <div class="prob-fill prob-fill--${clsIdx}" style="width: ${pctWidth}%;"></div>
            </div>
          </div>
        `;
      })
      .join("");
  }

  // ============================================================================
  // 5. SIMULATOR TAB A: UJI SAMPEL NYATA DATASET (40 SAMPEL)
  // ============================================================================
  function initSampleSimulator(data) {
    const samples = data.sampel_uji || [];
    const labelMap = data.metadata.label_kelas || DEFAULT_CLASS_LABELS;
    const selectEl = byId("select-sampel-uji");
    if (!selectEl || samples.length === 0) return;

    // Format persis: "Sampel #1 — RAM 2500 MB, Baterai 1500 mAh [Aktual: High Cost]"
    selectEl.innerHTML = samples
      .map((item, idx) => {
        const ramVal = item.spesifikasi?.ram ?? "-";
        const batVal = item.spesifikasi?.battery_power ?? "-";
        const actualName = getClassLabel(item.kelas_aktual, labelMap);
        const tagErr = item.status_hybrid === "Salah" ? " (Batas/Sulit)" : "";
        return `<option value="${idx}">Sampel #${item.id} — RAM ${ramVal} MB, Baterai ${batVal} mAh [Aktual: ${escapeHtml(actualName)}]${tagErr}</option>`;
      })
      .join("");

    selectEl.addEventListener("change", () => {
      state.selectedSampleIndex = Number(selectEl.value) || 0;
      renderSelectedSample();
    });

    byId("btn-prev-sampel")?.addEventListener("click", () => {
      state.selectedSampleIndex =
        (state.selectedSampleIndex - 1 + samples.length) % samples.length;
      selectEl.value = String(state.selectedSampleIndex);
      renderSelectedSample();
    });

    byId("btn-next-sampel")?.addEventListener("click", () => {
      state.selectedSampleIndex = (state.selectedSampleIndex + 1) % samples.length;
      selectEl.value = String(state.selectedSampleIndex);
      renderSelectedSample();
    });

    byId("btn-random-sampel")?.addEventListener("click", () => {
      if (samples.length <= 1) return;
      let nextIdx = state.selectedSampleIndex;
      while (nextIdx === state.selectedSampleIndex) {
        nextIdx = Math.floor(Math.random() * samples.length);
      }
      state.selectedSampleIndex = nextIdx;
      selectEl.value = String(state.selectedSampleIndex);
      renderSelectedSample();
    });

    state.selectedSampleIndex = 0;
    renderSelectedSample();
  }

  function renderSelectedSample() {
    if (!state.data) return;
    const samples = state.data.sampel_uji || [];
    const sample = samples[state.selectedSampleIndex];
    if (!sample) return;

    const labelMap = state.data.metadata.label_kelas || DEFAULT_CLASS_LABELS;
    const keptSet = new Set(state.data.hybrid_ga_rf.fitur_terpilih || []);

    // Urutkan spesifikasi: fitur aktif GA di bagian atas, lalu fitur yang dieliminasi GA
    const specEntries = Object.entries(sample.spesifikasi || {});
    specEntries.sort(([a], [b]) => {
      const aKept = keptSet.has(a) ? 0 : 1;
      const bKept = keptSet.has(b) ? 0 : 1;
      return aKept - bKept;
    });

    byId("sampel-spec-grid").innerHTML = specEntries
      .map(([feat, val]) => {
        const isKept = keptSet.has(feat);
        const meta = FEATURE_META[feat];
        const displayName = meta ? meta.label : feat;
        return `
          <div class="spec-item ${isKept ? "" : "spec-item--ignored"}" title="${escapeHtml(feat)} (${isKept ? "Dipakai Hybrid GA-RF" : "Dieliminasi GA"})">
            <span class="spec-item__name">${escapeHtml(displayName)} <code>${escapeHtml(feat)}</code></span>
            <span class="spec-item__val">${escapeHtml(formatFeatureValue(feat, val))}</span>
          </div>
        `;
      })
      .join("");

    const actualCls = sample.kelas_aktual;
    const baseCls = sample.prediksi_baseline;
    const hybCls = sample.prediksi_hybrid;
    const isHybCorrect = hybCls === actualCls;
    const isBaseCorrect = baseCls === actualCls;

    const statusBadge = byId("sampel-status-badge");
    statusBadge.textContent = `Prediksi Hybrid: ${isHybCorrect ? "BENAR ✓" : "MELESET ✕"}`;
    statusBadge.className = `verdict-badge ${isHybCorrect ? "verdict-badge--correct" : "verdict-badge--wrong"}`;

    byId("sampel-aktual-label").textContent = `${actualCls} — ${getClassLabel(actualCls, labelMap)}`;
    byId("sampel-baseline-label").textContent = `${baseCls} — ${getClassLabel(baseCls, labelMap)}`;

    const baseNote = byId("sampel-baseline-note");
    baseNote.textContent = isBaseCorrect ? "✓ Sesuai Aktual" : "✕ Meleset";
    baseNote.style.color = isBaseCorrect ? "var(--emerald)" : "var(--rose)";

    byId("sampel-hybrid-label").textContent = `${hybCls} — ${getClassLabel(hybCls, labelMap)}`;
    const hybNote = byId("sampel-hybrid-note");
    hybNote.textContent = isHybCorrect ? "✓ Sesuai Aktual" : "✕ Sampel Batas";
    hybNote.style.color = isHybCorrect ? "var(--emerald)" : "var(--rose)";

    renderProbabilityBars(
      byId("sampel-prob-bars"),
      sample.probabilitas_hybrid || [0, 0, 0, 0],
      labelMap,
      hybCls
    );
  }

  // ============================================================================
  // 6. SIMULATOR TAB B: INFERENSI KUSTOM CLIENT-SIDE & PENJELASAN FAKTOR UTAMA
  // ============================================================================
  /**
   * Menelusuri seluruh pohon keputusan yang diekspor dari model Hybrid GA-RF Python
   * (`while node is not leaf: go left if val <= threshold else right`),
   * menghitung rata-rata probabilitas 4 kelas (soft voting) serta suara mayoritas
   * per pohon (hard voting per simpul daun).
   *
   * @param {number[]} inputVector - Nilai fitur berurutan sesuai `model_trees_export.features`
   * @param {Array<Object>} trees - Array struktur pohon `{feature, threshold, left, right, value}`
   * @returns {{
   *   predictedClass: number,
   *   confidence: number,
   *   probabilities: number[],
   *   agreeingTrees: number,
   *   totalTrees: number,
   *   treeVotesPerClass: number[]
   * }}
   */
  function predictFromTrees(inputVector, trees) {
    const classProbSums = [0, 0, 0, 0];
    const treeVotesPerClass = [0, 0, 0, 0];
    const totalTrees = Array.isArray(trees) ? trees.length : 0;

    if (totalTrees === 0) {
      return {
        predictedClass: 0,
        confidence: 0,
        probabilities: [0.25, 0.25, 0.25, 0.25],
        agreeingTrees: 0,
        totalTrees: 0,
        treeVotesPerClass: [0, 0, 0, 0],
      };
    }

    for (let t = 0; t < totalTrees; t += 1) {
      const tree = trees[t];
      let node = 0;

      // Traversal dari root (0) hingga mencapai leaf node (left === -1 dan right === -1)
      while (tree.left[node] !== -1 && tree.right[node] !== -1) {
        const featIdx = tree.feature[node];
        const threshold = tree.threshold[node];
        const val = Number(inputVector[featIdx]);
        node = val <= threshold ? tree.left[node] : tree.right[node];
      }

      const leafValues = tree.value[node] || [0.25, 0.25, 0.25, 0.25];
      const leafSum = leafValues.reduce((acc, v) => acc + Number(v), 0) || 1;

      let bestTreeCls = 0;
      let bestTreeProb = -1;
      for (let c = 0; c < 4; c += 1) {
        const normProb = Number(leafValues[c] || 0) / leafSum;
        classProbSums[c] += normProb;
        if (normProb > bestTreeProb) {
          bestTreeProb = normProb;
          bestTreeCls = c;
        }
      }
      treeVotesPerClass[bestTreeCls] += 1;
    }

    const probabilities = classProbSums.map((sumVal) => sumVal / totalTrees);
    let predictedClass = 0;
    for (let c = 1; c < 4; c += 1) {
      if (probabilities[c] > probabilities[predictedClass]) {
        predictedClass = c;
      }
    }

    return {
      predictedClass,
      confidence: probabilities[predictedClass],
      probabilities,
      agreeingTrees: treeVotesPerClass[predictedClass],
      totalTrees,
      treeVotesPerClass,
    };
  }

  function classifyRangePosition(value, rangeObj) {
    const min = Number(rangeObj?.min ?? 0);
    const max = Number(rangeObj?.max ?? 100);
    const span = max - min || 1;
    const ratio = Math.max(0, Math.min(1, (Number(value) - min) / span));

    let category = "Sangat Tinggi";
    if (ratio < 0.25) {
      category = "Rendah";
    } else if (ratio < 0.55) {
      category = "Menengah";
    } else if (ratio < 0.85) {
      category = "Tinggi";
    }

    return { category, ratio };
  }

  function formatIdNumber(num) {
    return Number(num).toLocaleString("id-ID", { maximumFractionDigits: 1 });
  }

  function formatIdImportancePct(impValue) {
    return `${(Number(impValue || 0) * 100).toFixed(1).replace(".", ",")}%`;
  }

  /**
   * Menganalisis secara dinamis 3-4 fitur paling berpengaruh (`ram`, `battery_power`,
   * `px_width`, `px_height`) terhadap posisi nilainya pada rentang min-max dataset
   * beserta bobot feature importance dari JSON dalam 2-3 kalimat bahasa Indonesia.
   *
   * @param {Object<string, number>} inputMap
   * @param {number} predictedClass
   * @param {Object<string, {min:number, max:number, median:number}>} featureRanges
   * @param {Array<{fitur:string, importance:number}>|Object<string, number>} featureImportance
   * @returns {string}
   */
  function generateFactorExplanation(inputMap, predictedClass, featureRanges, featureImportance) {
    const labelMap = state.data?.metadata?.label_kelas || DEFAULT_CLASS_LABELS;
    const className = getClassLabel(predictedClass, labelMap);

    const fiMap = {};
    if (Array.isArray(featureImportance)) {
      featureImportance.forEach((item) => {
        if (item && item.fitur) {
          fiMap[item.fitur] = Number(item.importance) || 0;
        }
      });
    } else if (featureImportance && typeof featureImportance === "object") {
      Object.entries(featureImportance).forEach(([k, v]) => {
        fiMap[k] = Number(v) || 0;
      });
    }

    const ramVal = Number(inputMap?.ram ?? 0);
    const batVal = Number(inputMap?.battery_power ?? 0);
    const pxW = Number(inputMap?.px_width ?? 0);
    const pxH = Number(inputMap?.px_height ?? 0);
    const scH = Number(inputMap?.sc_h ?? 0);
    const fcVal = Number(inputMap?.fc ?? 0);

    const ramPos = classifyRangePosition(ramVal, featureRanges?.ram);
    const batPos = classifyRangePosition(batVal, featureRanges?.battery_power);
    const pxWPos = classifyRangePosition(pxW, featureRanges?.px_width);
    const pxHPos = classifyRangePosition(pxH, featureRanges?.px_height);

    const resAvgRatio = (pxWPos.ratio + pxHPos.ratio) / 2;
    let resCategory = "Sangat Tinggi";
    if (resAvgRatio < 0.25) resCategory = "Rendah";
    else if (resAvgRatio < 0.55) resCategory = "Menengah";
    else if (resAvgRatio < 0.85) resCategory = "Tinggi";

    const ramImpPct = formatIdImportancePct(fiMap.ram ?? 0.6329);
    const batImpPct = formatIdImportancePct(fiMap.battery_power ?? 0.1107);
    const resImpVal = (fiMap.px_width ?? 0.0848) + (fiMap.px_height ?? 0.0787);
    const resImpPct = formatIdImportancePct(resImpVal);
    const top4TotalPct = formatIdImportancePct(
      (fiMap.ram ?? 0.6329) + (fiMap.battery_power ?? 0.1107) + resImpVal
    );

    const targetRatioCenter = Number(predictedClass) / 3;
    const secondaryRatioAvg = (batPos.ratio + resAvgRatio) / 2;
    const isSecondaryAligned = Math.abs(secondaryRatioAvg - targetRatioCenter) <= 0.36;

    const sentence1 =
      `Faktor utama: Kapasitas RAM sebesar ${formatIdNumber(ramVal)} MB (kategori ${ramPos.category}, bobot pengaruh ${ramImpPct}) menjadi pendorong utama perangkat masuk kelas ${className} (Kelas ${predictedClass}).`;

    const sentence2 = isSecondaryAligned
      ? `Keputusan ini diperkuat oleh daya baterai ${formatIdNumber(batVal)} mAh (kategori ${batPos.category}, bobot ${batImpPct}) serta resolusi layar ${formatIdNumber(pxW)} × ${formatIdNumber(pxH)} px (kategori ${resCategory}, bobot gabungan ${resImpPct}).`
      : `Prediksi tersebut turut mempertimbangkan kombinasi daya baterai ${formatIdNumber(batVal)} mAh (kategori ${batPos.category}, bobot ${batImpPct}) dan resolusi layar ${formatIdNumber(pxW)} × ${formatIdNumber(pxH)} px (kategori ${resCategory}, bobot gabungan ${resImpPct}) pada pencabangan pohon keputusan.`;

    const sentence3 =
      `Keempat spesifikasi inti ini menyumbang ${top4TotalPct} dari total bobot keputusan model Hybrid GA-RF, sedangkan tinggi layar (${formatIdNumber(scH)} cm), kamera depan (${formatIdNumber(fcVal)} MP), dan konektivitas biner berperan sebagai penyesuai akhir.`;

    return `${sentence1} ${sentence2} ${sentence3}`;
  }

  function clampToFeatureRange(rawVal, rangeObj) {
    const min = Number(rangeObj?.min ?? 0);
    const max = Number(rangeObj?.max ?? 100);
    const fallback = Number(rangeObj?.median ?? min);
    const parsed = Number(rawVal);
    if (Number.isNaN(parsed)) return fallback;
    return Math.min(max, Math.max(min, parsed));
  }

  function setFeatureControlValue(feat, rawVal, ranges) {
    const range = ranges[feat] || { min: 0, max: 100, median: 50 };
    const meta = FEATURE_META[feat] || { isBinary: false, step: 1 };
    const clamped = clampToFeatureRange(rawVal, range);

    if (meta.isBinary) {
      const binVal = Math.round(clamped) >= 1 ? 1 : 0;
      const hiddenEl = byId(`num-${feat}`);
      if (hiddenEl) hiddenEl.value = String(binVal);

      document.querySelectorAll(`.binary-seg-btn[data-bin-feat="${feat}"]`).forEach((btn) => {
        const isSelected = Number(btn.dataset.binVal) === binVal;
        btn.classList.toggle("active", isSelected);
        btn.setAttribute("aria-pressed", isSelected ? "true" : "false");
      });
      return;
    }

    const rngEl = byId(`rng-${feat}`);
    const numEl = byId(`num-${feat}`);
    if (numEl) numEl.value = String(clamped);
    if (rngEl) {
      const sliderVal = meta.step >= 1 ? Math.round(clamped) : clamped;
      rngEl.value = String(sliderVal);
    }
  }

  function readFeatureControlValue(feat, rangeObj) {
    const numEl = byId(`num-${feat}`);
    if (!numEl || String(numEl.value).trim() === "") {
      return Number(rangeObj?.median ?? 0);
    }
    return clampToFeatureRange(numEl.value, rangeObj);
  }

  function setActivePresetButton(presetKey) {
    document.querySelectorAll("#custom-preset-group .preset-btn[data-preset]").forEach((btn) => {
      const isMatch = Boolean(presetKey) && btn.dataset.preset === presetKey;
      btn.classList.toggle("active", isMatch);
      btn.setAttribute("aria-pressed", isMatch ? "true" : "false");
    });
  }

  function applyCustomPreset(presetKey) {
    if (!state.data) return;
    const exportModel = state.data.model_trees_export;
    const features = exportModel?.features || [];
    const ranges = exportModel?.feature_ranges || {};

    if (presetKey === "reset") {
      features.forEach((feat) => {
        const med = ranges[feat]?.median ?? 0;
        setFeatureControlValue(feat, med, ranges);
      });
      setActivePresetButton("reset");
      runCustomPrediction();
      return;
    }

    const presetValues = CUSTOM_PRESETS[presetKey];
    if (!presetValues) return;

    features.forEach((feat) => {
      const targetVal =
        presetValues[feat] !== undefined ? presetValues[feat] : (ranges[feat]?.median ?? 0);
      setFeatureControlValue(feat, targetVal, ranges);
    });

    setActivePresetButton(presetKey);
    runCustomPrediction();
  }

  function initCustomSimulator(data) {
    const exportModel = data.model_trees_export;
    if (!exportModel || !Array.isArray(exportModel.features)) return;

    const features = exportModel.features;
    const ranges = exportModel.feature_ranges || {};
    const trees = exportModel.trees || [];

    const numericFeatures = features
      .filter((f) => !(FEATURE_META[f]?.isBinary))
      .sort((a, b) => {
        const idxA = NUMERIC_DISPLAY_ORDER.indexOf(a);
        const idxB = NUMERIC_DISPLAY_ORDER.indexOf(b);
        return (idxA === -1 ? 99 : idxA) - (idxB === -1 ? 99 : idxB);
      });

    const binaryFeatures = features
      .filter((f) => Boolean(FEATURE_META[f]?.isBinary))
      .sort((a, b) => {
        const idxA = BINARY_DISPLAY_ORDER.indexOf(a);
        const idxB = BINARY_DISPLAY_ORDER.indexOf(b);
        return (idxA === -1 ? 99 : idxA) - (idxB === -1 ? 99 : idxB);
      });

    byId("kustom-feature-count-note").textContent =
      `${numericFeatures.length} Fitur Numerik (Slider + Angka) • ${binaryFeatures.length} Fitur Biner (Tidak / Ya)`;
    byId("kustom-trees-badge").textContent = `${trees.length} Pohon Keputusan`;

    const numericCardsHtml = numericFeatures
      .map((feat) => {
        const range = ranges[feat] || { min: 0, max: 100, median: 50 };
        const meta = FEATURE_META[feat] || { label: feat, unit: "", step: 1, isBinary: false };
        const stepVal = meta.step || 1;
        const unitHtml = meta.unit
          ? ` <span class="input-control-card__unit">(${escapeHtml(meta.unit)})</span>`
          : "";
        const initSliderVal = stepVal >= 1 ? Math.round(Number(range.median)) : range.median;

        return `
          <div class="input-control-card">
            <div class="input-control-card__top">
              <label for="num-${escapeHtml(feat)}" class="input-control-card__label">
                ${escapeHtml(meta.label)}${unitHtml}
              </label>
              <span class="input-control-card__code">${escapeHtml(feat)}</span>
            </div>
            <div class="input-control-card__slider-row">
              <input
                type="range"
                id="rng-${escapeHtml(feat)}"
                class="range-slider"
                data-feat="${escapeHtml(feat)}"
                min="${range.min}"
                max="${range.max}"
                step="${stepVal}"
                value="${initSliderVal}"
                aria-label="${escapeHtml(meta.label)}"
              />
              <input
                type="number"
                id="num-${escapeHtml(feat)}"
                class="number-box"
                data-feat="${escapeHtml(feat)}"
                min="${range.min}"
                max="${range.max}"
                step="${stepVal}"
                value="${range.median}"
              />
            </div>
            <div class="input-control-card__minmax">
              <span>Min: ${formatIdNumber(range.min)}</span>
              <span>Median: ${formatIdNumber(range.median)}</span>
              <span>Maks: ${formatIdNumber(range.max)}</span>
            </div>
          </div>
        `;
      })
      .join("");

    const binaryCardsHtml = binaryFeatures
      .map((feat) => {
        const range = ranges[feat] || { min: 0, max: 1, median: 0 };
        const meta = FEATURE_META[feat] || { label: feat, unit: "", step: 1, isBinary: true };
        const initBinVal = Math.round(Number(range.median)) >= 1 ? 1 : 0;

        return `
          <div class="input-control-card binary-control-card">
            <div class="input-control-card__top">
              <span class="input-control-card__label">${escapeHtml(meta.label)}</span>
              <span class="input-control-card__code">${escapeHtml(feat)}</span>
            </div>
            <input type="hidden" id="num-${escapeHtml(feat)}" data-feat="${escapeHtml(feat)}" value="${initBinVal}" />
            <div class="binary-seg-group" role="group" aria-label="${escapeHtml(meta.label)}">
              <button
                type="button"
                class="binary-seg-btn ${initBinVal === 0 ? "active" : ""}"
                data-bin-feat="${escapeHtml(feat)}"
                data-bin-val="0"
                aria-pressed="${initBinVal === 0 ? "true" : "false"}"
              >
                Tidak
              </button>
              <button
                type="button"
                class="binary-seg-btn ${initBinVal === 1 ? "active" : ""}"
                data-bin-feat="${escapeHtml(feat)}"
                data-bin-val="1"
                aria-pressed="${initBinVal === 1 ? "true" : "false"}"
              >
                Ya
              </button>
            </div>
          </div>
        `;
      })
      .join("");

    const gridEl = byId("kustom-inputs-grid");
    gridEl.innerHTML = `
      <div class="inputs-group-block">
        <div class="inputs-group-block__label">
          <span>Spesifikasi Utama Numerik (${numericFeatures.length} Fitur)</span>
          <span>Geser slider atau ketik angka</span>
        </div>
        <div class="custom-inputs-grid">
          ${numericCardsHtml}
        </div>
      </div>
      <div class="inputs-group-block">
        <div class="inputs-group-block__label">
          <span>Dukungan Konektivitas Biner (${binaryFeatures.length} Fitur)</span>
          <span>Pilih Tidak (0) / Ya (1)</span>
        </div>
        <div class="binary-inputs-grid">
          ${binaryCardsHtml}
        </div>
      </div>
    `;

    // Sinkronisasi 2 arah untuk 6 fitur numerik + Live Update
    numericFeatures.forEach((feat) => {
      const rngEl = byId(`rng-${feat}`);
      const numEl = byId(`num-${feat}`);
      const range = ranges[feat] || { min: 0, max: 100, median: 50 };

      rngEl?.addEventListener("input", () => {
        if (numEl) numEl.value = rngEl.value;
        setActivePresetButton(null);
        runCustomPrediction();
      });

      numEl?.addEventListener("input", () => {
        setActivePresetButton(null);
        if (String(numEl.value).trim() === "") return;
        const parsed = Number(numEl.value);
        if (!Number.isNaN(parsed)) {
          const clamped = clampToFeatureRange(parsed, range);
          if (rngEl) rngEl.value = String(Math.round(clamped));
          runCustomPrediction();
        }
      });

      numEl?.addEventListener("blur", () => {
        setFeatureControlValue(feat, numEl.value, ranges);
        runCustomPrediction();
      });
    });

    // Event klik Segmented Button (Tidak / Ya) untuk 3 fitur biner + Live Update
    gridEl.querySelectorAll(".binary-seg-btn[data-bin-feat]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const feat = btn.dataset.binFeat;
        const val = Number(btn.dataset.binVal);
        setFeatureControlValue(feat, val, ranges);
        setActivePresetButton(null);
        runCustomPrediction();
      });
    });

    // Baris 4 Tombol Preset Cepat di bagian atas Tab B
    document.querySelectorAll("#custom-preset-group .preset-btn[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        applyCustomPreset(btn.dataset.preset);
      });
    });

    // Tombol manual "Prediksi Kelas Harga" pada form
    byId("form-simulasi-kustom")?.addEventListener("submit", (ev) => {
      ev.preventDefault();
      numericFeatures.forEach((feat) => {
        const numEl = byId(`num-${feat}`);
        if (numEl) setFeatureControlValue(feat, numEl.value, ranges);
      });
      runCustomPrediction(true);
    });

    // Tombol sekunder "Reset (Nilai Median)" di bawah form
    byId("btn-reset-median")?.addEventListener("click", () => {
      applyCustomPreset("reset");
    });

    // Prediksi awal dengan nilai default Median
    setActivePresetButton("reset");
    runCustomPrediction();
  }

  function runCustomPrediction(withManualPulse = false) {
    if (!state.data) return;
    const exportModel = state.data.model_trees_export;
    const labelMap = state.data.metadata.label_kelas || DEFAULT_CLASS_LABELS;
    const features = exportModel.features || [];
    const ranges = exportModel.feature_ranges || {};
    const trees = exportModel.trees || [];
    const featureImportance = state.data.hybrid_ga_rf?.feature_importance || [];

    const inputMap = {};
    features.forEach((feat) => {
      inputMap[feat] = readFeatureControlValue(feat, ranges[feat]);
    });

    // Urutan pembacaan inputVector mengikuti model_trees_export.features secara ketat
    const inputVector = features.map((feat) => inputMap[feat]);

    const result = predictFromTrees(inputVector, trees);
    const cls = result.predictedClass;
    const clsName = getClassLabel(cls, labelMap);

    const heroBox = byId("kustom-result-hero");
    if (heroBox) {
      heroBox.className = `prediction-hero prediction-hero--class-${cls}`;
      if (withManualPulse) {
        heroBox.classList.add("prediction-hero--pulse");
        setTimeout(() => heroBox.classList.remove("prediction-hero--pulse"), 220);
      }
    }

    byId("kustom-pred-title").textContent = `Kelas ${cls} — ${clsName}`;
    byId("kustom-pred-confidence").textContent = `${(result.confidence * 100).toFixed(1)}%`;

    const votesEl = byId("kustom-pred-votes");
    if (votesEl) {
      votesEl.textContent = `${result.agreeingTrees} / ${result.totalTrees} pohon sepakat`;
    }

    renderProbabilityBars(byId("kustom-prob-bars"), result.probabilities, labelMap, cls, {
      digits: 1,
    });

    const explanationText = generateFactorExplanation(
      inputMap,
      cls,
      ranges,
      featureImportance
    );
    const notesEl = byId("kustom-dominant-notes");
    if (notesEl) {
      notesEl.textContent = explanationText;
    }
  }

  // ============================================================================
  // INTERAKSI UI (SWITCH TAB SIMULATOR & FILTER TABEL PER KELAS)
  // ============================================================================
  function bindInteractiveControls() {
    // Segmented button Tabel Metrik Per Kelas
    document.querySelectorAll(".seg-btn[data-class-view]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".seg-btn[data-class-view]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.classViewMode = btn.dataset.classView || "comparison";
        renderPerClassMetricsTable();
      });
    });

    // Navigasi 2 Tab Simulator (Tab A & Tab B)
    const tabButtons = document.querySelectorAll(".tab-btn[data-tab-target]");
    tabButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const targetId = btn.dataset.tabTarget;
        tabButtons.forEach((b) => {
          const active = b === btn;
          b.classList.toggle("active", active);
          b.setAttribute("aria-selected", active ? "true" : "false");
        });

        document.querySelectorAll(".tab-panel").forEach((panel) => {
          const isMatch = panel.id === targetId;
          panel.classList.toggle("active", isMatch);
          panel.hidden = !isMatch;
        });
      });
    });

    // Lazy-load gambar PNG di laci lampiran hanya saat dibuka agar 0 error 404 jika skrip EDA belum dijalankan
    const assetsDrawer = byId("static-assets-drawer");
    assetsDrawer?.addEventListener("toggle", () => {
      if (!assetsDrawer.open) return;
      assetsDrawer.querySelectorAll("img[data-src]").forEach((img) => {
        const src = img.getAttribute("data-src");
        if (!src) return;
        img.addEventListener(
          "error",
          () => {
            const fig = img.closest("figure");
            if (fig) fig.hidden = true;
          },
          { once: true }
        );
        img.src = src;
        img.removeAttribute("data-src");
      });
    });
  }

  // ============================================================================
  // ENTRY POINT UTAMA SAAT HALAMAN DIMUAT
  // ============================================================================
  async function initApp() {
    bindInteractiveControls();

    try {
      const data = await fetchExperimentData();
      state.data = data;

      renderHeroAndMeta(data);
      renderKpiCards(data);
      renderMainComparisonTable(data);
      renderPerClassMetricsTable();
      renderAllCharts(data);
      renderFeatureSelectionPills(data);
      renderConfusionMatrices(data);
      initSampleSimulator(data);
      initCustomSimulator(data);
    } catch (err) {
      if (err && err.isPlaceholder) {
        showFetchErrorBanner(
          `File <code>web_frontend/data_hasil.json</code> ditemukan namun masih kosong (placeholder). Silakan jalankan <code>python python_engine/03_hybrid_ga_rf.py</code> terlebih dahulu agar hasil eksperimen diekspor otomatis, lalu muat ulang halaman ini.`
        );
      } else {
        showFetchErrorBanner(
          `Pembacaan <code>fetch('./data_hasil.json')</code> gagal (umumnya akibat pemblokiran CORS pada protokol <code>file:///</code>). Jalankan melalui ekstensi <strong>Live Server</strong> di VS Code (misal <code>http://127.0.0.1:5500/web_frontend/index.html</code>) atau perintah <code>python -m http.server 8000</code>.`
        );
      }
      console.warn("[GA-RF Dashboard] Info pemuatan data_hasil.json:", err.message || err);
    }
  }

  // Ekspor fungsi predictFromTrees & generateFactorExplanation ke window agar mudah diuji lewat Console saat demo
  window.predictFromTrees = predictFromTrees;
  window.generateFactorExplanation = generateFactorExplanation;

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initApp);
  } else {
    initApp();
  }
})();
