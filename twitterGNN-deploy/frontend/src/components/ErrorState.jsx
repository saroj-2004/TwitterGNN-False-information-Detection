export default function ErrorState({ message }) {
  return (
    <div className="error-box">
      <span className="error-icon">⚠️</span>
      <div>
        <div style={{ fontWeight: 600, marginBottom: '0.25rem' }}>Error</div>
        <div>{message}</div>
      </div>
    </div>
  )
}
