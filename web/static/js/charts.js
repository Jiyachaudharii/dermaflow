// DermaFlow dashboard charts: one series each (blue), thin rounded bars, recessive grid,
// hover tooltip on every bar, table view alongside (in the page).
(function () {
  const SERIES = "#257de0", GRID = "#e7e7e7", AXIS = "#c2c2c2", INK2 = "#666666";
  const font = { family: 'system-ui, -apple-system, "Segoe UI", sans-serif', size: 12 };
  Chart.defaults.font = font;
  Chart.defaults.color = INK2;
  const read = id => JSON.parse(document.getElementById(id).textContent);
  const base = (horizontal, fmt) => ({
    indexAxis: horizontal ? "y" : "x",
    maintainAspectRatio: false,
    animation: false,
    plugins: {
      legend: { display: false },             // single series: the card title names it
      tooltip: { backgroundColor: "#191919", padding: 10, displayColors: false,
                 callbacks: { label: c => fmt(c.raw, c.dataIndex) } },
    },
    scales: {
      [horizontal ? "x" : "y"]: { beginAtZero: true, grid: { color: GRID }, border: { display: false },
                                   ticks: { callback: v => fmt(v), maxRotation: 0, maxTicksLimit: 6 } },
      [horizontal ? "y" : "x"]: { grid: { display: false }, border: { color: AXIS } },
    },
  });
  const bar = { backgroundColor: SERIES, hoverBackgroundColor: "#1b64be", borderRadius: 4,
                borderSkipped: "start", maxBarThickness: 22, categoryPercentage: 0.8, barPercentage: 0.9 };

  const site = read("data-site");
  new Chart(document.getElementById("chart-site"), {
    type: "bar",
    data: { labels: site.map(r => r.label), datasets: [{ ...bar, data: site.map(r => r.images) }] },
    options: base(true, (v, i) => i === undefined ? Number(v).toLocaleString()
      : `${Number(v).toLocaleString()} images · ${site[i].malignant} malignant`),
  });

  const age = read("data-age");
  new Chart(document.getElementById("chart-age"), {
    type: "bar",
    // n under each band, so small groups (e.g. 90s) are visibly small samples
    data: { labels: age.map(r => [r.label, "n=" + (r.images >= 1000 ? (r.images / 1000).toFixed(1) + "k" : r.images)]),
            datasets: [{ ...bar, data: age.map(r => r.images ? r.malignant / r.images : 0) }] },
    options: (() => {
      const o = base(false, (v, i) => i === undefined ? (v * 100).toFixed(0) + "%"
        : `${(v * 100).toFixed(2)}% malignant · ${age[i].malignant} of ${Number(age[i].images).toLocaleString()} images`);
      o.scales.x.ticks = { autoSkip: false, maxRotation: 0, font: { size: 11 } };
      return o;
    })(),
  });
})();
