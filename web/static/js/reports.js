// Reports charts. ROC: two series (slot 1 blue, slot 2 orange) with legend + direct labels
// and a dashed chance line; volume: one series, no legend. Tooltips on every mark.
(function () {
  const S1 = "#257de0", S2 = "#f47230", GRID = "#e7e7e7", AXIS = "#c2c2c2", INK2 = "#666666", INK = "#191919";
  Chart.defaults.font = { family: 'system-ui, -apple-system, "Segoe UI", sans-serif', size: 12 };
  Chart.defaults.color = INK2;
  const tip = { backgroundColor: INK, padding: 10, displayColors: true, boxPadding: 4 };
  const read = id => { const el = document.getElementById(id); return el ? JSON.parse(el.textContent) : null; };

  const roc = read("data-roc");
  if (roc && document.getElementById("chart-roc")) {
    const pts = c => c.fpr.map((x, i) => ({ x, y: c.tpr[i] }));
    const line = (label, data, color) => ({ label, data, borderColor: color, backgroundColor: color, borderWidth: 2,
      pointRadius: 0, pointHoverRadius: 5, pointHitRadius: 8, showLine: true, tension: 0 });
    // direct labels at the curves' shoulders, in text ink beside a colored swatch
    const labels = {
      id: "directLabels",
      afterDatasetsDraw(chart) {
        const { ctx, scales: { x, y } } = chart;
        const put = (fx, fy, color, text) => {
          ctx.save(); ctx.fillStyle = color; ctx.fillRect(x.getPixelForValue(fx), y.getPixelForValue(fy) - 5, 10, 10);
          ctx.fillStyle = INK; ctx.font = "12px system-ui, sans-serif"; ctx.textBaseline = "middle";
          ctx.fillText(text, x.getPixelForValue(fx) + 14, y.getPixelForValue(fy)); ctx.restore();
        };
        put(0.30, 0.93, S1, `Image model ${roc.eff_auc.toFixed(3)}`);
        put(0.45, 0.55, S2, `Metadata only ${roc.meta_auc.toFixed(3)}`);
      },
    };
    new Chart(document.getElementById("chart-roc"), {
      type: "scatter",
      data: { datasets: [
        line("EfficientNet-B0 (image)", pts(roc.eff), S1),
        line("Metadata only", pts(roc.meta), S2),
        { label: "Chance", data: [{ x: 0, y: 0 }, { x: 1, y: 1 }], borderColor: AXIS, borderDash: [4, 4], borderWidth: 1,
          pointRadius: 0, pointHitRadius: 0, showLine: true },
      ] },
      options: {
        maintainAspectRatio: false, animation: false,
        interaction: { mode: "nearest", intersect: false },
        plugins: {
          legend: { position: "bottom", labels: { boxWidth: 10, boxHeight: 10, filter: i => i.text !== "Chance" } },
          tooltip: { ...tip, filter: i => i.dataset.label !== "Chance",
                     callbacks: { label: c => `${c.dataset.label}: sensitivity ${(c.raw.y * 100).toFixed(1)}% at ${(100 - c.raw.x * 100).toFixed(1)}% specificity` } },
        },
        scales: {
          x: { min: 0, max: 1, title: { display: true, text: "False positive rate (1 − specificity)" },
               grid: { color: GRID }, border: { color: AXIS }, ticks: { maxTicksLimit: 6 } },
          y: { min: 0, max: 1, title: { display: true, text: "Sensitivity" }, grid: { color: GRID }, border: { display: false },
               ticks: { maxTicksLimit: 6 } },
        },
      },
      plugins: [labels],
    });
  }

  const vol = read("data-volume");
  if (vol && vol.length && document.getElementById("chart-volume")) {
    new Chart(document.getElementById("chart-volume"), {
      type: "bar",
      data: { labels: vol.map(r => r.label.slice(5)),
              datasets: [{ data: vol.map(r => r.n), backgroundColor: S1, hoverBackgroundColor: "#1b64be", borderRadius: 4,
                           borderSkipped: "start", maxBarThickness: 22 }] },
      options: {
        maintainAspectRatio: false, animation: false,
        plugins: { legend: { display: false },
                   tooltip: { ...tip, displayColors: false, callbacks: { title: c => vol[c[0].dataIndex].label,
                     label: c => `${c.raw} analyses · ${vol[c.dataIndex].malignant} flagged malignant` } } },
        scales: { y: { beginAtZero: true, grid: { color: GRID }, border: { display: false }, ticks: { precision: 0, maxTicksLimit: 6 } },
                  x: { grid: { display: false }, border: { color: AXIS }, ticks: { maxRotation: 0 } } },
      },
    });
  }
})();
