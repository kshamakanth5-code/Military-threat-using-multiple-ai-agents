const sharpObjectLabels = new Set([
  'scissors', 'scissor', 'pair of scissors', 'knife', 'kitchen knife',
  'pocket knife', 'dagger', 'blade', 'sharp blade', 'gun',
])

function isSharpObjectDetection(detection) {
  const label = String(detection.label || '').trim().toLowerCase().replaceAll('_', ' ').replaceAll('-', ' ')
  return detection.objectCategory === 'sharp_object' || sharpObjectLabels.has(label)
}

export default function DetectionLabel({ detection }) {
  const label = detection.isPerson
    ? 'Human'
    : isSharpObjectDetection(detection)
      ? `${detection.isCandidate && !detection.confirmed ? 'Possible: ' : ''}${detection.label === 'sharp object' ? 'Sharp object' : `Sharp object · ${(detection.label || 'unknown').replace(/^./, (letter) => letter.toUpperCase())}`}${detection.confirmed ? ' · confirmed' : ''}`
      : detection.isHarmless
        ? 'Non-sharp object'
        : (detection.isThreat || detection.isSharp)
          ? detection.isCandidate && !detection.confirmed ? `Possible: ${detection.label}` : `Threat: ${detection.label}${detection.confirmed ? ' · confirmed' : ''}`
          : `Object: ${detection.label || 'object'}`

  return (
    <span className="absolute -top-6 left-0 whitespace-nowrap bg-white px-1.5 py-1 text-[10px] font-semibold text-black">
      {label} {detection.confidence}%
    </span>
  )
}
