import { useState, useCallback, useEffect, useRef } from 'react'
import EventSelector from './components/EventSelector.jsx'
import EventDetails from './components/EventDetails.jsx'
import PredictionCard from './components/PredictionCard.jsx'
import ConfidenceChart from './components/ConfidenceChart.jsx'
import PropagationGraph from './components/PropagationGraph.jsx'
import GraphStatistics from './components/GraphStatistics.jsx'
import ErrorState from './components/ErrorState.jsx'

const INFERENCE_STEPS = [
  { step: 1, label: 'Reading Twitter16 propagation tree data & node attributes...' },
  { step: 2, label: 'Tokenising source tweet with Twitter-RoBERTa encoder...' },
  { step: 3, label: 'Building Top-Down and Bottom-Up sparse adjacency matrices...' },
  { step: 4, label: 'Extracting 768-D semantic representation via mean pooling...' },
  { step: 5, label: 'Computing 16-D structural, temporal and subtree node features...' },
  { step: 6, label: 'Propagating 3-layer Top-Down message passing (GCN + GAT)...' },
  { step: 7, label: 'Propagating 3-layer Bottom-Up message passing (GCN + GAT)...' },
  { step: 8, label: 'Learning ASAG per-node adaptive gate blending...' },
  { step: 9, label: 'Cross-attention fusion & 4-class classifier logits softmax...' },
]

const API = ''

export default function App() {
  const [selectedId, setSelectedId]         = useState(null)
  const [eventMeta, setEventMeta]           = useState(null)
  const [result, setResult]                 = useState(null)
  const [loading, setLoading]               = useState(false)
  const [currentStepIdx, setCurrentStepIdx] = useState(-1)
  const [error, setError]                   = useState(null)
  const [replayCounter, setReplayCounter]   = useState(0)

  const handleAnalyze = useCallback(async (eventId) => {
    if (!eventId) return
    setSelectedId(eventId)
    setLoading(true)
    setError(null)
    setResult(null)

    try {
      for (let i = 0; i < 4; i++) {
        setCurrentStepIdx(i)
        await new Promise(r => setTimeout(r, 180))
      }

      const metaRes = await fetch(`${API}/api/events/${eventId}`)
      if (!metaRes.ok) throw new Error((await metaRes.json()).detail || 'Event not found')
      const meta = await metaRes.json()
      setEventMeta(meta)

      for (let i = 4; i < 9; i++) {
        setCurrentStepIdx(i)
        await new Promise(r => setTimeout(r, 220))
      }

      const predRes = await fetch(`${API}/api/predict/${eventId}`, { method: 'POST' })
      if (!predRes.ok) throw new Error((await predRes.json()).detail || 'Inference failed')
      const pred = await predRes.json()

      setCurrentStepIdx(9)
      await new Promise(r => setTimeout(r, 150))
      setResult(pred)
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }, [])

  const handleReplay = useCallback(() => {
    const target = selectedId || result?.event_id
    if (target) {
      handleAnalyze(target)
    }
  }, [selectedId, result, handleAnalyze])

  const handleReset = useCallback(() => {
    setSelectedId(null)
    setEventMeta(null)
    setResult(null)
    setLoading(false)
    setCurrentStepIdx(-1)
    setError(null)
  }, [])

  return (
    <div className="app">
      {/* ── 1. HEADER ── */}
      <header className="app-header">
        <div className="brand-wrapper">
          <div className="brand-icon">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
              <circle cx="18" cy="5" r="3" fill="#ffffff" stroke="none" />
              <circle cx="6" cy="12" r="3" fill="#ffffff" stroke="none" />
              <circle cx="18" cy="19" r="3" fill="#ffffff" stroke="none" />
              <line x1="8.6" y1="10.7" x2="15.4" y2="6.3" stroke="#ffffff" strokeWidth="2" />
              <line x1="8.6" y1="13.3" x2="15.4" y2="17.7" stroke="#ffffff" strokeWidth="2" />
            </svg>
          </div>
          <div className="brand-text">
            <h1>
              TwitterGNN
              <span className="brand-badge">Minor Project</span>
            </h1>
            <div className="brand-sub">
              Bi-Directional Graph Neural Network for Rumor & False Information Detection
            </div>
          </div>
        </div>
      </header>

      {/* ── 2. TWO-COLUMN DASHBOARD (ELIMINATES ALL DEAD SPACE) ── */}
      <div className="app-container">
        {/* Left Column: Fixed Sidebar Panel */}
        <aside className="dashboard-sidebar">
          <div className="card">
            <div className="card-header">
              <div className="card-title">
                <svg className="card-title-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <rect x="3" y="3" width="7" height="7" rx="1" />
                  <rect x="14" y="3" width="7" height="7" rx="1" />
                  <rect x="14" y="14" width="7" height="7" rx="1" />
                  <rect x="3" y="14" width="7" height="7" rx="1" />
                </svg>
                <span>Event Selection</span>
              </div>
            </div>
            <EventSelector
              apiBase={API}
              onAnalyze={handleAnalyze}
              selectedId={selectedId}
              setSelectedId={setSelectedId}
              disabled={loading}
              onReset={handleReset}
            />
          </div>
        </aside>

        {/* Right Column: Stacked Analysis Cards */}
        <main className="dashboard-main-content">
          {/* Top: Source Tweet Context */}
          <section className="card">
            <div className="card-header">
              <div className="card-title">
                <svg className="card-title-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />
                </svg>
                <span>Source Tweet Context</span>
              </div>
            </div>
            <EventDetails meta={eventMeta} result={result} />
          </section>

          {/* Live Step Progression Runner */}
          {loading && (
            <div className="card fade-up progress-runner">
              <div className="runner-header">
                <div className="runner-title">
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                    <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2" />
                  </svg>
                  <span>Simulating GNN Propagation & Neural Forward Pass</span>
                </div>
                <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.72rem', color: 'var(--sky)' }}>
                  Step {Math.min(currentStepIdx + 1, 9)} of 9
                </div>
              </div>

              <div className="runner-steps-list">
                {INFERENCE_STEPS.map((st, i) => {
                  let status = 'waiting'
                  let icon = '○'
                  if (currentStepIdx === i) {
                    status = 'active'
                    icon = '●'
                  } else if (currentStepIdx > i) {
                    status = 'done'
                    icon = '✓'
                  }
                  return (
                    <div key={st.step} className={`runner-step-item ${status}`}>
                      <span className="step-indicator">{icon}</span>
                      <span>{st.label}</span>
                      {status === 'active' && <span className="step-status-tag" style={{ color: 'var(--sky)' }}>running...</span>}
                      {status === 'done' && <span className="step-status-tag" style={{ color: 'var(--c-nonrumor)' }}>complete</span>}
                    </div>
                  )
                })}
              </div>
            </div>
          )}

          {/* Error Notification */}
          {error && !loading && (
            <div className="fade-up">
              <ErrorState message={error} />
            </div>
          )}

          {/* Middle: Prediction & Propagation Graph Canvas (Directly Under Source Tweet) */}
          {result && !loading && (
            <>
              <div className="middle-analysis-grid fade-up">
                {/* Left: Prediction + Softmax Distribution */}
                <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
                  <div>
                    <div className="card-header">
                      <div className="card-title">
                        <svg className="card-title-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                          <circle cx="12" cy="12" r="10" />
                          <path d="m9 12 2 2 4-4" />
                        </svg>
                        <span>Model Output</span>
                      </div>
                    </div>
                    <PredictionCard result={result} />
                  </div>

                  <div>
                    <div className="card-header" style={{ marginBottom: '0.4rem' }}>
                      <div className="card-title">
                        <svg className="card-title-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                          <path d="M3 3v18h18" />
                          <path d="M18 17V9" />
                          <path d="M13 17V5" />
                          <path d="M8 17v-3" />
                        </svg>
                        <span>Softmax Class Distribution</span>
                      </div>
                    </div>
                    <ConfidenceChart result={result} />
                  </div>
                </div>

                {/* Right: Propagation Graph Canvas */}
                <div id="propagation-tree-card" className="card">
                  <div className="card-header">
                    <div className="card-title">
                      <svg className="card-title-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                        <circle cx="6" cy="6" r="3" />
                        <circle cx="6" cy="18" r="3" />
                        <circle cx="18" cy="12" r="3" />
                        <line x1="8.59" y1="7.41" x2="15.42" y2="10.59" />
                        <line x1="8.59" y1="16.59" x2="15.42" y2="13.41" />
                      </svg>
                      <span>Propagation Tree Cascade</span>
                    </div>
                  </div>
                  <PropagationGraph result={result} replayTrigger={replayCounter} />
                </div>
              </div>

              {/* Bottom: Cascade Telemetry & Model Summary */}
              <div className="card fade-up">
                <div className="card-header">
                  <div className="card-title">
                    <svg className="card-title-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                      <rect x="2" y="3" width="20" height="14" rx="2" ry="2" />
                      <line x1="8" y1="21" x2="16" y2="21" />
                      <line x1="12" y1="17" x2="12" y2="21" />
                    </svg>
                    <span>Cascade Telemetry & Model Summary</span>
                  </div>
                </div>
                <GraphStatistics result={result} onReplay={handleReplay} />
              </div>
            </>
          )}

          {/* Initial State Placeholder when no event is analyzed */}
          {!loading && !error && !result && (
            <div className="card fade-up" style={{ padding: '3rem 1.5rem', textAlign: 'center' }}>
              <div style={{ width: '48px', height: '48px', margin: '0 auto 1.1rem', borderRadius: '12px', background: 'var(--sky-dim)', border: '1px solid rgba(56, 189, 248, 0.3)', display: 'flex', alignItems: 'center', justifyContent: 'center', color: 'var(--sky)', boxShadow: '0 0 16px var(--sky-glow)' }}>
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                  <circle cx="6" cy="6" r="3" />
                  <circle cx="6" cy="18" r="3" />
                  <circle cx="18" cy="12" r="3" />
                  <line x1="8.59" y1="7.41" x2="15.42" y2="10.59" />
                  <line x1="8.59" y1="16.59" x2="15.42" y2="13.41" />
                </svg>
              </div>
              <h3 style={{ fontSize: '1.1rem', fontWeight: 700, color: 'var(--text-main)', marginBottom: '0.4rem' }}>
                Select an Event to Run GNN Inference
              </h3>
              <p style={{ maxWidth: '480px', margin: '0 auto', color: 'var(--text-muted)', fontSize: '0.82rem', lineHeight: 1.5 }}>
                Choose an event from the sidebar dropdown or search by Event ID to simulate graph propagation and predict veracity.
              </p>
            </div>
          )}
        </main>
      </div>
    </div>
  )
}