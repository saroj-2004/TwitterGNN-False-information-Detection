import { useState, useCallback, useRef } from 'react'
import EventSelector from './components/EventSelector.jsx'
import EventDetails from './components/EventDetails.jsx'
import PredictionCard from './components/PredictionCard.jsx'
import ConfidenceChart from './components/ConfidenceChart.jsx'
import PropagationGraph from './components/PropagationGraph.jsx'
import InferenceSimulation from './components/InferenceSimulation.jsx'
import ModelEvidence from './components/ModelEvidence.jsx'
import GraphStatistics from './components/GraphStatistics.jsx'
import AnalysisSummary from './components/AnalysisSummary.jsx'
import ErrorState from './components/ErrorState.jsx'

const API = ''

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

export default function App() {
  const [selectedId, setSelectedId]         = useState(null)
  const [eventMeta, setEventMeta]           = useState(null)
  const [result, setResult]                 = useState(null)
  const [loading, setLoading]               = useState(false)
  const [currentStepIdx, setCurrentStepIdx] = useState(-1)
  const [error, setError]                   = useState(null)

  const isSimulatingRef = useRef(false)

  const runSimulationSequence = useCallback(async (eventId) => {
    isSimulatingRef.current = true
    setLoading(true)
    setError(null)
    setResult(null)

    try {
      for (let i = 0; i < 4; i++) {
        setCurrentStepIdx(i)
        await new Promise(r => setTimeout(r, 220))
      }

      const metaRes = await fetch(`${API}/api/events/${eventId}`)
      if (!metaRes.ok) throw new Error((await metaRes.json()).detail || 'Event not found')
      const meta = await metaRes.json()
      setEventMeta(meta)

      for (let i = 4; i < 9; i++) {
        setCurrentStepIdx(i)
        await new Promise(r => setTimeout(r, 260))
      }

      const predRes = await fetch(`${API}/api/predict/${eventId}`, { method: 'POST' })
      if (!predRes.ok) throw new Error((await predRes.json()).detail || 'Inference failed')
      const pred = await predRes.json()

      setCurrentStepIdx(9)
      await new Promise(r => setTimeout(r, 180))
      setResult(pred)
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
      isSimulatingRef.current = false
    }
  }, [])

  const handleAnalyze = useCallback((eventId) => {
    if (!eventId) return
    runSimulationSequence(eventId)
  }, [runSimulationSequence])

  const handleReplay = useCallback(() => {
    if (selectedId) {
      runSimulationSequence(selectedId)
    }
  }, [selectedId, runSimulationSequence])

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
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <circle cx="12" cy="12" r="3" />
              <path d="M3 9a9 9 0 0 1 9-6v6H6" />
              <path d="M21 15a9 9 0 0 1-9 6v-6h6" />
              <path d="M12 3a9 9 0 0 1 9 9h-6V6" />
              <path d="M12 21a9 9 0 0 1-9-9h6v6" />
            </svg>
          </div>
          <div className="brand-text">
            <h1>
              TwitterGNN
              <span className="brand-badge">Inference v1.0</span>
            </h1>
            <div className="brand-sub">
              TRAINED ON TWITTER15 · INFERENCE ON TWITTER16
            </div>
          </div>
        </div>

        <div className="header-meta">
          <div className="meta-chip">
            <span className="status-dot" />
            <span>Model: <strong>HYBRID GCN+GAT (ASAG)</strong></span>
          </div>
          <div className="meta-chip">
            <span>CV Acc: <strong style={{color:'#10b981'}}>81.74% ± 1.58%</strong></span>
          </div>
        </div>
      </header>

      <main className="app-main">
        {/* ── 2. ROW 1: EVENT SELECTION & SOURCE POST ── */}
        <div className="selector-row">
          <div className="card">
            <div className="card-header">
              <div className="card-title">
                <svg className="card-title-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <rect x="3" y="3" width="7" height="7" rx="1"/>
                  <rect x="14" y="3" width="7" height="7" rx="1"/>
                  <rect x="14" y="14" width="7" height="7" rx="1"/>
                  <rect x="3" y="14" width="7" height="7" rx="1"/>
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

          <div className="card">
            <div className="card-header">
              <div className="card-title">
                <svg className="card-title-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <path d="M23 3a10.9 10.9 0 0 1-3.14 1.53 4.48 4.48 0 0 0-7.86 3v1A10.66 10.66 0 0 1 3 4s-4 9 5 13a11.64 11.64 0 0 1-7 2c9 5 20 0 20-11.5a4.5 4.5 0 0 0-.08-.83A7.72 7.72 0 0 0 23 3z"/>
                </svg>
                <span>Source Tweet Context</span>
              </div>
            </div>
            <EventDetails meta={eventMeta} result={result} />
          </div>
        </div>

        {/* ── 3. LIVE STEP PROGRESSION BANNER ── */}
        {loading && (
          <div className="card full-row fade-up progress-runner">
            <div className="runner-header">
              <div className="runner-title">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                  <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>
                </svg>
                <span>Simulating GNN Propagation & Neural Forward Pass</span>
              </div>
              <div style={{fontFamily:'var(--font-mono)', fontSize:'0.72rem', color:'var(--sky)'}}>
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
                    {status === 'active' && <span className="step-status-tag" style={{color:'var(--sky)'}}>running...</span>}
                    {status === 'done' && <span className="step-status-tag" style={{color:'var(--emerald)'}}>complete</span>}
                  </div>
                )
              })}
            </div>
          </div>
        )}

        {/* Error Notification */}
        {error && !loading && (
          <div className="full-row fade-up">
            <ErrorState message={error} />
          </div>
        )}

        {/* ── 4. PREDICTION & PROPAGATION GRAPH ── */}
        {result && !loading && (
          <>
            <div className="main-grid fade-up">
              {/* Left: Prediction + Confidence */}
              <div className="card" style={{display:'flex', flexDirection:'column', gap:'1.25rem'}}>
                <div>
                  <div className="card-header">
                    <div className="card-title">
                      <svg className="card-title-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                        <circle cx="12" cy="12" r="10" />
                        <path d="m9 12 2 2 4-4" />
                      </svg>
                      <span>Model Prediction</span>
                    </div>
                  </div>
                  <PredictionCard result={result} />
                </div>

                <div>
                  <div className="card-header" style={{marginBottom:'0.5rem'}}>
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
              <div className="card">
                <div className="card-header">
                  <div className="card-title">
                    <svg className="card-title-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                      <circle cx="6" cy="6" r="3"/>
                      <circle cx="6" cy="18" r="3"/>
                      <circle cx="18" cy="12" r="3"/>
                      <line x1="8.59" y1="7.41" x2="15.42" y2="10.59"/>
                      <line x1="8.59" y1="16.59" x2="15.42" y2="13.41"/>
                    </svg>
                    <span>Propagation Tree Architecture</span>
                  </div>
                </div>
                <PropagationGraph result={result} />
              </div>
            </div>

            {/* ── 5. GNN COMPUTATIONAL DAG SIMULATION ── */}
            <div className="card full-row fade-up">
              <div className="card-header">
                <div className="card-title">
                  <svg className="card-title-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <path d="M4 14.899A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 2.5 8.242"/>
                    <path d="M12 12v9"/>
                    <path d="m8 17 4 4 4-4"/>
                  </svg>
                  <span>Computational Graph & GNN Execution Pipeline</span>
                </div>
              </div>
              <InferenceSimulation activeStep={currentStepIdx} isAnalyzing={loading} result={result} />
            </div>

            {/* ── 6. MODEL EVIDENCE & GRAPH METRICS ── */}
            <div className="stats-pipeline-row fade-up">
              <div className="card">
                <div className="card-header">
                  <div className="card-title">
                    <svg className="card-title-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                      <path d="M2 12h20"/>
                      <path d="M20 12v8H4v-8"/>
                      <path d="m4 4 8 8 8-8"/>
                    </svg>
                    <span>Model Gating & Feature Evidence</span>
                  </div>
                </div>
                <ModelEvidence result={result} />
              </div>

              <div className="card">
                <div className="card-header">
                  <div className="card-title">
                    <svg className="card-title-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                      <path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/>
                      <rect x="8" y="2" width="8" height="4" rx="1" ry="1"/>
                    </svg>
                    <span>Cascade Metrics & Experiment Context</span>
                  </div>
                </div>
                <GraphStatistics result={result} />
              </div>
            </div>

            {/* ── 7. ANALYSIS SUMMARY STRIP ── */}
            <div className="card full-row fade-up">
              <div className="card-header">
                <div className="card-title">
                  <svg className="card-title-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <circle cx="12" cy="12" r="10"/>
                    <line x1="12" y1="16" x2="12" y2="12"/>
                    <line x1="12" y1="8" x2="12.01" y2="8"/>
                  </svg>
                  <span>Evaluation & Session Summary</span>
                </div>
              </div>
              <AnalysisSummary result={result} onReplay={handleReplay} />
            </div>
          </>
        )}

        {/* ── 8. INITIAL HERO STATE ── */}
        {!loading && !error && !result && (
          <div className="card full-row fade-up" style={{padding:'3rem 2rem', textAlign:'center'}}>
            <div style={{width:'48px', height:'48px', margin:'0 auto 1.25rem', borderRadius:'12px', background:'var(--sky-dim)', border:'1px solid rgba(56, 189, 248, 0.25)', display:'flex', alignItems:'center', justifyContent:'center', color:'var(--sky)'}}>
              <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <circle cx="6" cy="6" r="3"/>
                <circle cx="6" cy="18" r="3"/>
                <circle cx="18" cy="12" r="3"/>
                <line x1="8.59" y1="7.41" x2="15.42" y2="10.59"/>
                <line x1="8.59" y1="16.59" x2="15.42" y2="13.41"/>
              </svg>
            </div>
            <h3 style={{fontSize:'1.15rem', fontWeight:700, color:'var(--text-main)', marginBottom:'0.4rem', letterSpacing:'-0.01em'}}>
              GNN Social Cascade Rumor Detection Studio
            </h3>
            <p style={{maxWidth:'580px', margin:'0 auto', color:'var(--text-muted)', fontSize:'0.82rem', lineHeight:1.6}}>
              Select any event from the <strong>Twitter16</strong> benchmark or click one of the quick <strong>Demo Controls</strong> to simulate the full neural forward pass.
            </p>
            <div style={{marginTop:'1.5rem', display:'flex', gap:'0.6rem', justifyContent:'center', flexWrap:'wrap'}}>
              <span className="meta-chip">Training: <strong>Twitter15</strong></span>
              <span className="meta-chip">Inference: <strong>Twitter16 (818 cascades)</strong></span>
              <span className="meta-chip">Backbone: <strong>BiGCN + BiGAT (ASAG)</strong></span>
            </div>
          </div>
        )}
      </main>
    </div>
  )
}