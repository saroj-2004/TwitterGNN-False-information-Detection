export default function LoadingState({ message }) {
  return (
    <div className="loading-overlay">
      <div className="spinner" />
      <div className="loading-text">{message || 'Loading...'}</div>
    </div>
  )
}
