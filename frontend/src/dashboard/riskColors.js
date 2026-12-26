export function riskHeatColor(risk, alpha) {
  if (risk >= 95) return `rgba(106, 0, 180, ${alpha})`
  if (risk >= 90) return `rgba(235, 30, 35, ${alpha})`
  if (risk >= 75) return `rgba(245, 125, 20, ${alpha})`
  if (risk >= 60) return `rgba(250, 205, 35, ${alpha})`
  if (risk >= 30) return `rgba(35, 190, 90, ${alpha})`
  return `rgba(35, 100, 235, ${alpha})`
}
