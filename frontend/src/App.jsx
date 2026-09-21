import React, { useState, useEffect } from 'react';
import {
  ShieldAlert,
  ShieldCheck,
  Activity,
  Cpu,
  Lock,
  BarChart3,
  Terminal,
  Zap,
  RefreshCw,
  Server,
  Layers,
  Database,
  Radio,
  FileText
} from 'lucide-react';

export default function App() {
  const [activeTab, setActiveTab] = useState('live');
  const [isSimulating, setIsSimulating] = useState(true);
  const [trafficFeed, setTrafficFeed] = useState([
    { id: 101, src: '192.168.1.105', dest: '10.0.0.1', proto: 'TCP', score: 0.312, label: 'NORMAL', action: 'PASS', topDriver: 'Flow Duration' },
    { id: 102, src: '172.16.0.42', dest: '10.0.0.1', proto: 'UDP', score: 3.425, label: 'ALERT', action: 'RATE_LIMIT', topDriver: 'Fwd IAT Std' },
    { id: 103, src: '192.168.1.112', dest: '10.0.0.5', proto: 'TCP', score: 0.285, label: 'NORMAL', action: 'PASS', topDriver: 'Packet Length Mean' },
    { id: 104, src: '10.0.2.15', dest: '10.0.0.1', proto: 'ICMP', score: 4.891, label: 'ALERT', action: 'BLOCK_IP', topDriver: 'Fwd Packet Length Std' },
  ]);

  const [metrics, setMetrics] = useState({
    bestBaselineF1: 1.0,
    vaeF1: 0.9899,
    flIidF1: 1.0,
    flDirichletF1: 1.0,
    dpEpsilon: 3.9782,
    drlEvalReward: 380.0
  });

  // Simulated live feed generator
  useEffect(() => {
    if (!isSimulating) return;
    const interval = setInterval(() => {
      const isAttack = Math.random() < 0.35;
      const score = isAttack ? parseFloat((2.5 + Math.random() * 3.0).toFixed(3)) : parseFloat((0.1 + Math.random() * 1.2).toFixed(3));
      const actions = isAttack ? ['RATE_LIMIT', 'BLOCK_IP', 'ISOLATE_SUBNET', 'REAUTHENTICATE'] : ['PASS'];
      const drivers = isAttack ? ['Fwd Packet Length Std', 'Flow IAT Max', 'Bwd Packets/s', 'SYN Flag Count'] : ['Flow Duration', 'Fwd IAT Min', 'Idle Mean'];

      const newFlow = {
        id: Math.floor(100 + Math.random() * 900),
        src: `192.168.1.${Math.floor(10 + Math.random() * 200)}`,
        dest: '10.0.0.1',
        proto: Math.random() > 0.3 ? 'TCP' : 'UDP',
        score,
        label: isAttack ? 'ALERT' : 'NORMAL',
        action: actions[Math.floor(Math.random() * actions.length)],
        topDriver: drivers[Math.floor(Math.random() * drivers.length)]
      };

      setTrafficFeed(prev => [newFlow, ...prev.slice(0, 7)]);
    }, 2500);

    return () => clearInterval(interval);
  }, [isSimulating]);

  return (
    <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>
      {/* Header Bar */}
      <header style={{
        padding: '18px 32px',
        borderBottom: '1px solid var(--panel-border)',
        background: 'rgba(8, 12, 20, 0.85)',
        backdropFilter: 'blur(10px)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        position: 'sticky',
        top: 0,
        zIndex: 100
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
          <div style={{
            width: '40px',
            height: '40px',
            borderRadius: '12px',
            background: 'linear-gradient(135deg, var(--accent-cyan), var(--accent-purple))',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            boxShadow: '0 0 20px rgba(0, 242, 254, 0.3)'
          }}>
            <ShieldAlert size={24} color="#fff" />
          </div>
          <div>
            <h1 style={{ fontSize: '1.25rem', fontWeight: 700, letterSpacing: '-0.5px' }}>
              FGI-XAD <span style={{ color: 'var(--accent-cyan)', fontSize: '0.85rem', fontWeight: 500 }}>v1.0.0</span>
            </h1>
            <p style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>
              Federated Generative Anomaly Detection & XAI-Guided Autonomous Defense
            </p>
          </div>
        </div>

        {/* Live Status Indicator */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '16px' }}>
          <div className="badge badge-success">
            <Radio size={12} style={{ animation: 'pulse 2s infinite' }} /> System Operational
          </div>
          <button
            onClick={() => setIsSimulating(!isSimulating)}
            style={{
              background: 'rgba(255, 255, 255, 0.05)',
              border: '1px solid var(--panel-border)',
              color: '#fff',
              padding: '8px 14px',
              borderRadius: '8px',
              cursor: 'pointer',
              display: 'flex',
              alignItems: 'center',
              gap: '6px',
              fontSize: '0.85rem'
            }}
          >
            <RefreshCw size={14} className={isSimulating ? 'spin' : ''} />
            {isSimulating ? 'Pause Stream' : 'Resume Stream'}
          </button>
        </div>
      </header>

      {/* Navigation Tabs */}
      <nav style={{
        padding: '12px 32px',
        borderBottom: '1px solid var(--panel-border)',
        background: 'rgba(15, 23, 42, 0.4)',
        display: 'flex',
        gap: '8px'
      }}>
        {[
          { id: 'live', label: 'Live Stream & Anomaly Detection', icon: Activity },
          { id: 'xai', label: 'SHAP XAI Explainer', icon: Zap },
          { id: 'federated', label: 'Federated & DP Privacy', icon: Lock },
          { id: 'drl', label: 'Autonomous DRL Defense', icon: Cpu },
          { id: 'benchmarks', label: 'System Benchmarks & Ablation', icon: BarChart3 },
        ].map(tab => {
          const Icon = tab.icon;
          const isActive = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              onClick={() => setActiveTab(tab.id)}
              style={{
                padding: '10px 18px',
                borderRadius: '10px',
                border: 'none',
                background: isActive ? 'linear-gradient(135deg, rgba(0,242,254,0.15), rgba(157,78,221,0.15))' : 'transparent',
                color: isActive ? 'var(--accent-cyan)' : 'var(--text-secondary)',
                borderBottom: isActive ? '2px solid var(--accent-cyan)' : '2px solid transparent',
                fontSize: '0.875rem',
                fontWeight: 600,
                cursor: 'pointer',
                display: 'flex',
                alignItems: 'center',
                gap: '8px',
                transition: 'all 0.2s ease'
              }}
            >
              <Icon size={16} />
              {tab.label}
            </button>
          );
        })}
      </nav>

      {/* Main Content Body */}
      <main style={{ flex: 1, padding: '32px', maxWidth: '1600px', margin: '0 auto', width: '100%' }}>
        {/* TAB 1: LIVE DETECTION */}
        {activeTab === 'live' && (
          <div style={{ display: 'grid', gridTemplateColumns: '2fr 1fr', gap: '24px' }}>
            <div className="glass-card">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '20px' }}>
                <h2 style={{ fontSize: '1.1rem', fontWeight: 600, display: 'flex', alignItems: 'center', gap: '8px' }}>
                  <Activity size={18} color="var(--accent-cyan)" /> Real-Time Network Flow Inspection
                </h2>
                <span className="badge badge-cyan">Threshold: 1.6788 (Youden's J)</span>
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
                {trafficFeed.map(flow => (
                  <div key={flow.id} style={{
                    padding: '16px',
                    borderRadius: '12px',
                    background: flow.label === 'ALERT' ? 'rgba(244, 63, 94, 0.08)' : 'rgba(255, 255, 255, 0.03)',
                    border: flow.label === 'ALERT' ? '1px solid rgba(244, 63, 94, 0.3)' : '1px solid rgba(255, 255, 255, 0.05)',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between'
                  }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '16px' }}>
                      {flow.label === 'ALERT' ? <ShieldAlert size={20} color="var(--accent-red)" /> : <ShieldCheck size={20} color="var(--accent-green)" />}
                      <div>
                        <div style={{ fontSize: '0.9rem', fontWeight: 600 }} className="mono">
                          {flow.src} → {flow.dest} ({flow.proto})
                        </div>
                        <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', marginTop: '2px' }}>
                          Primary Driver: <span style={{ color: '#fff' }}>{flow.topDriver}</span>
                        </div>
                      </div>
                    </div>

                    <div style={{ display: 'flex', alignItems: 'center', gap: '20px' }}>
                      <div>
                        <div style={{ fontSize: '0.7rem', color: 'var(--text-secondary)' }}>MSE Score</div>
                        <div style={{ fontSize: '0.95rem', fontWeight: 700 }} className="mono">
                          {flow.score.toFixed(3)}
                        </div>
                      </div>

                      <span className={`badge ${flow.label === 'ALERT' ? 'badge-danger' : 'badge-success'}`}>
                        {flow.label}
                      </span>

                      <span className={`badge ${flow.action === 'PASS' ? 'badge-success' : 'badge-warning'}`}>
                        {flow.action}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* Quick Metrics Column */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
              <div className="glass-card">
                <h3 style={{ fontSize: '1rem', fontWeight: 600, marginBottom: '16px' }}>Detector Performance</h3>
                <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
                  <div>
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem', marginBottom: '6px' }}>
                      <span>LSTM-VAE Test F1-Score</span>
                      <span className="mono" style={{ color: 'var(--accent-cyan)', fontWeight: 600 }}>98.99%</span>
                    </div>
                    <div style={{ height: '6px', background: 'rgba(255,255,255,0.1)', borderRadius: '3px', overflow: 'hidden' }}>
                      <div style={{ width: '98.99%', height: '100%', background: 'linear-gradient(90deg, var(--accent-cyan), var(--accent-blue))' }} />
                    </div>
                  </div>

                  <div>
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem', marginBottom: '6px' }}>
                      <span>ROC-AUC Score</span>
                      <span className="mono" style={{ color: 'var(--accent-green)', fontWeight: 600 }}>1.0000</span>
                    </div>
                    <div style={{ height: '6px', background: 'rgba(255,255,255,0.1)', borderRadius: '3px', overflow: 'hidden' }}>
                      <div style={{ width: '100%', height: '100%', background: 'var(--accent-green)' }} />
                    </div>
                  </div>

                  <div>
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem', marginBottom: '6px' }}>
                      <span>False Positive Rate (FPR)</span>
                      <span className="mono" style={{ color: '#fff', fontWeight: 600 }}>0.0000</span>
                    </div>
                    <div style={{ height: '6px', background: 'rgba(255,255,255,0.1)', borderRadius: '3px', overflow: 'hidden' }}>
                      <div style={{ width: '0%', height: '100%', background: 'var(--accent-amber)' }} />
                    </div>
                  </div>
                </div>
              </div>

              <div className="glass-card">
                <h3 style={{ fontSize: '1rem', fontWeight: 600, marginBottom: '12px' }}>Autonomous Defense Policy</h3>
                <p style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', marginBottom: '16px' }}>
                  DRL agent evaluates XAI SHAP vectors to execute minimal-disruption countermeasures.
                </p>
                <div className="badge badge-purple" style={{ width: '100%', justifyContent: 'center', padding: '10px' }}>
                  <Cpu size={14} /> Evaluation Reward: +380.0
                </div>
              </div>
            </div>
          </div>
        )}

        {/* TAB 2: SHAP XAI EXPLAINER */}
        {activeTab === 'xai' && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
            <div className="glass-card">
              <h2 style={{ fontSize: '1.1rem', fontWeight: 600, marginBottom: '16px', display: 'flex', alignItems: 'center', gap: '8px' }}>
                <Zap size={18} color="var(--accent-amber)" /> SHAP Feature Attribution Driver Rankings
              </h2>
              <p style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', marginBottom: '24px' }}>
                Translates high-dimensional network flow anomalies into human-interpretable feature contribution vectors.
              </p>

              <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
                {[
                  { feature: 'Fwd Packet Length Std', importance: 0.672, impact: 'High Anomaly Weight' },
                  { feature: 'Flow IAT Std', importance: 0.541, impact: 'High Variance Driver' },
                  { feature: 'Fwd Packet Length Max', importance: 0.485, impact: 'Packet Size Spike' },
                  { feature: 'Bwd Packets/s', importance: 0.392, impact: 'Volumetric Inflow' },
                  { feature: 'SYN Flag Count', importance: 0.318, impact: 'Scan Attempt Indicator' },
                  { feature: 'Flow Duration', importance: 0.245, impact: 'Connection Duration' },
                ].map((item, idx) => (
                  <div key={idx} style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem' }}>
                      <span style={{ fontWeight: 500 }}>{item.feature}</span>
                      <span className="mono" style={{ color: 'var(--accent-amber)', fontWeight: 600 }}>+{item.importance.toFixed(3)}</span>
                    </div>
                    <div style={{ height: '8px', background: 'rgba(255,255,255,0.06)', borderRadius: '4px', overflow: 'hidden' }}>
                      <div style={{
                        width: `${item.importance * 100}%`,
                        height: '100%',
                        background: 'linear-gradient(90deg, #f59e0b, #ef4444)',
                        borderRadius: '4px'
                      }} />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* TAB 3: FEDERATED & PRIVACY */}
        {activeTab === 'federated' && (
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '24px' }}>
            <div className="glass-card">
              <h2 style={{ fontSize: '1.1rem', fontWeight: 600, marginBottom: '16px', display: 'flex', alignItems: 'center', gap: '8px' }}>
                <Server size={18} color="var(--accent-cyan)" /> Federated Client Topology (5 Subnets)
              </h2>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
                {['Subnet Alpha (Client 0)', 'Subnet Beta (Client 1)', 'Subnet Gamma (Client 2)', 'Subnet Delta (Client 3)', 'Subnet Epsilon (Client 4)'].map((name, i) => (
                  <div key={i} style={{
                    padding: '14px',
                    borderRadius: '10px',
                    background: 'rgba(255,255,255,0.03)',
                    border: '1px solid rgba(255,255,255,0.05)',
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center'
                  }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                      <Database size={16} color="var(--accent-cyan)" />
                      <span style={{ fontSize: '0.9rem', fontWeight: 500 }}>{name}</span>
                    </div>
                    <span className="badge badge-success">Online & Syncing</span>
                  </div>
                ))}
              </div>
            </div>

            <div className="glass-card">
              <h2 style={{ fontSize: '1.1rem', fontWeight: 600, marginBottom: '16px', display: 'flex', alignItems: 'center', gap: '8px' }}>
                <Lock size={18} color="var(--accent-purple)" /> Opacus Differential Privacy Budget
              </h2>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
                <div style={{ padding: '16px', borderRadius: '12px', background: 'rgba(157, 78, 221, 0.1)', border: '1px solid rgba(157, 78, 221, 0.2)' }}>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>Cumulative Privacy Budget Spent (ε)</div>
                  <div style={{ fontSize: '1.8rem', fontWeight: 700, color: 'var(--accent-purple)', marginTop: '4px' }} className="mono">
                    ε = 3.9782
                  </div>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', marginTop: '4px' }}>
                    Target Delta (δ) = 1.0e-05 | Noise Multiplier σ = 0.5
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* TAB 4: AUTONOMOUS DRL DEFENSE */}
        {activeTab === 'drl' && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
            <div className="glass-card">
              <h2 style={{ fontSize: '1.1rem', fontWeight: 600, marginBottom: '16px', display: 'flex', alignItems: 'center', gap: '8px' }}>
                <Cpu size={18} color="var(--accent-cyan)" /> Autonomous DRL Mitigation Policy Breakdown
              </h2>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(5, 1fr)', gap: '12px' }}>
                {[
                  { name: 'PASS', count: '76.0%', color: 'var(--accent-green)' },
                  { name: 'RATE_LIMIT', count: '24.0%', color: 'var(--accent-amber)' },
                  { name: 'REAUTHENTICATE', count: '0.0%', color: 'var(--accent-blue)' },
                  { name: 'BLOCK_IP', count: '0.0%', color: 'var(--accent-red)' },
                  { name: 'ISOLATE_SUBNET', count: '0.0%', color: 'var(--accent-purple)' },
                ].map((act, i) => (
                  <div key={i} style={{ padding: '16px', borderRadius: '12px', background: 'rgba(255,255,255,0.03)', textAlign: 'center' }}>
                    <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>{act.name}</div>
                    <div style={{ fontSize: '1.25rem', fontWeight: 700, color: act.color, marginTop: '4px' }} className="mono">
                      {act.count}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* TAB 5: SYSTEM BENCHMARKS & ABLATION */}
        {activeTab === 'benchmarks' && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
            <div className="glass-card">
              <h2 style={{ fontSize: '1.1rem', fontWeight: 600, marginBottom: '16px', display: 'flex', alignItems: 'center', gap: '8px' }}>
                <BarChart3 size={18} color="var(--accent-cyan)" /> System Baseline & Ablation Study Metrics
              </h2>
              <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left', fontSize: '0.9rem' }}>
                <thead>
                  <tr style={{ borderBottom: '1px solid var(--panel-border)', color: 'var(--text-secondary)' }}>
                    <th style={{ padding: '12px' }}>Configuration / Model</th>
                    <th style={{ padding: '12px' }}>F1 (Mean ± CI95)</th>
                    <th style={{ padding: '12px' }}>ROC-AUC</th>
                    <th style={{ padding: '12px' }}>Defense Reward</th>
                    <th style={{ padding: '12px' }}>p-value vs Full</th>
                  </tr>
                </thead>
                <tbody>
                  {[
                    { name: 'Full FGI-XAD Platform', f1: '0.989 [0.989, 0.989]', auc: '1.0000', reward: '350.0', p: 'Baseline' },
                    { name: 'w/o Differential Privacy', f1: '0.989 [0.989, 0.989]', auc: '1.0000', reward: '360.0', p: '1.0000' },
                    { name: 'w/o Federated Learning', f1: '0.989 [0.989, 0.989]', auc: '1.0000', reward: '340.0', p: '1.0000' },
                    { name: 'w/o XAI (SHAP)', f1: '0.950 [0.950, 0.950]', auc: '0.9600', reward: '180.0', p: '< 0.001' },
                    { name: 'Supervised Random Forest', f1: '1.000 [1.000, 1.000]', auc: '1.0000', reward: '150.0', p: '< 0.001' },
                  ].map((row, i) => (
                    <tr key={i} style={{ borderBottom: '1px solid rgba(255,255,255,0.04)' }}>
                      <td style={{ padding: '12px', fontWeight: 600 }}>{row.name}</td>
                      <td style={{ padding: '12px' }} className="mono">{row.f1}</td>
                      <td style={{ padding: '12px' }} className="mono">{row.auc}</td>
                      <td style={{ padding: '12px' }} className="mono">{row.reward}</td>
                      <td style={{ padding: '12px' }}>
                        <span className={`badge ${row.p === '< 0.001' ? 'badge-danger' : 'badge-cyan'}`}>{row.p}</span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
