import { useState, useEffect, useRef } from 'react';

// Icons (using basic SVG components for rapid implementation)
const CameraIcon = ({ className = "w-6 h-6" }) => (
  <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" strokeWidth={1.5} stroke="currentColor" className={className}>
    <path strokeLinecap="round" strokeLinejoin="round" d="M6.827 6.175A2.31 2.31 0 0 1 5.186 7.23c-.38.054-.757.112-1.134.175C2.999 7.58 2.25 8.507 2.25 9.574V18a2.25 2.25 0 0 0 2.25 2.25h15A2.25 2.25 0 0 0 21.75 18V9.574c0-1.067-.75-1.994-1.802-2.169a47.865 47.865 0 0 0-1.134-.175 2.31 2.31 0 0 1-1.64-1.055l-.822-1.316a2.192 2.192 0 0 0-1.736-1.039 48.774 48.774 0 0 0-5.232 0 2.192 2.192 0 0 0-1.736 1.039l-.821 1.316Z" />
    <path strokeLinecap="round" strokeLinejoin="round" d="M16.5 12.75a4.5 4.5 0 1 1-9 0 4.5 4.5 0 0 1 9 0ZM18.75 10.5h.008v.008h-.008V10.5Z" />
  </svg>
);

const AlertIcon = ({ className = "w-6 h-6" }) => (
  <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" strokeWidth={1.5} stroke="currentColor" className={className}>
    <path strokeLinecap="round" strokeLinejoin="round" d="M14.857 17.082a23.848 23.848 0 0 0 5.454-1.31A8.967 8.967 0 0 1 18 9.75V9A6 6 0 0 0 6 9v.75a8.967 8.967 0 0 1-2.312 6.022c1.733.64 3.56 1.085 5.455 1.31m5.714 0a24.255 24.255 0 0 1-5.714 0m5.714 0a3 3 0 1 1-5.714 0M3.124 7.5A8.969 8.969 0 0 1 5.292 3m13.416 0a8.969 8.969 0 0 1 2.168 4.5" />
  </svg>
);

// Types
interface AlertData {
  id: string;
  time: string;
  message: string;
}

function App() {
  const [activeTab, setActiveTab] = useState<'feed' | 'alerts'>('feed');
  const [wsStatus, setWsStatus] = useState<'connected' | 'disconnected'>('disconnected');
  
  const [isEmergencyActive, setIsEmergencyActive] = useState(false);
  const [alerts, setAlerts] = useState<AlertData[]>([]);
  
  const ws = useRef<WebSocket | null>(null);

  useEffect(() => {
    // Attempt WebSocket Connection
    const connectWs = () => {
      ws.current = new WebSocket('ws://localhost:8000/ws');

      ws.current.onopen = () => {
        setWsStatus('connected');
      };

      ws.current.onclose = () => {
        setWsStatus('disconnected');
        // Reconnect logic after 3 seconds
        setTimeout(connectWs, 3000);
      };

      ws.current.onerror = () => {
        ws.current?.close();
      };

      ws.current.onmessage = (event) => {
        try {
          // Assume the backend sends some JSON like { type: 'alert', message: 'Ambulance detected at Intersection A' }
          // Or just raw string matches
          const data = event.data;
          
          // Basic heuristic. Adapt based on actual payload.
          if (data.includes('ambulance') || data.includes('emergency')) {
            setIsEmergencyActive(true);
            setAlerts(prev => [
              {
                id: Math.random().toString(36).substring(7),
                time: new Date().toLocaleTimeString(),
                message: typeof data === 'string' ? data : 'EMERGENCY VEHICLE DETECTED',
              },
              ...prev
            ]);
            // Optional: Auto-switch to alerts tab on emergency
            setActiveTab('alerts');
          } else {
             // Log normal events or other telemetry if needed
             if (data.trim() !== '') {
               setAlerts(prev => [
                {
                  id: Math.random().toString(36).substring(7),
                  time: new Date().toLocaleTimeString(),
                  message: typeof data === 'string' ? data : JSON.stringify(data),
                },
                ...prev
              ]);
             }
          }
        } catch (e) {
          console.error("WS Parse Error", e);
        }
      };
    };

    connectWs();

    return () => {
      if (ws.current) {
        ws.current.close();
      }
    };
  }, []);

  const handleClearEmergency = () => {
    setIsEmergencyActive(false);
  };

  return (
    <div className="bg-slate-900 min-h-screen flex justify-center selection:bg-cyan-500/30">
      {/* Mobile Constraint Wrapper */}
      <div className="w-full max-w-md bg-slate-950 min-h-screen relative flex flex-col shadow-2xl border-x border-slate-800/50">
        
        {/* Header */}
        <header className="bg-slate-900 border-b border-slate-800 pt-12 pb-4 px-4 sticky top-0 z-20">
          <div className="flex justify-between items-center">
            <h1 className="text-xl font-bold tracking-tight text-slate-100">DTSR Responder</h1>
          </div>
        </header>

        {/* Main Content Area */}
        <main className="flex-1 overflow-y-auto pb-24 scroll-smooth">
          {activeTab === 'feed' ? (
            <div className="p-4 flex flex-col gap-4">
              <h2 className="text-sm font-semibold text-slate-400 tracking-wider uppercase">Optical Stream Alpha</h2>
              
              <div className="relative rounded-xl overflow-hidden border border-slate-800 bg-black aspect-video flex items-center justify-center shadow-lg">
                <img 
                  src="http://localhost:8001/cam/0" 
                  alt="Live Feed" 
                  className="w-full h-auto object-contain rounded-lg border border-slate-700" 
                  onError={(e) => {
                     (e.target as HTMLImageElement).style.display = 'none';
                     (e.target as HTMLImageElement).nextElementSibling?.classList.remove('hidden');
                  }}
                />
                
                {/* Fallback View */}
                <div className="hidden absolute inset-0 flex flex-col items-center justify-center bg-slate-900">
                  <CameraIcon className="w-12 h-12 text-slate-700 mb-2" />
                  <span className="text-slate-500 text-sm font-medium">Camera Feed Offline</span>
                </div>

                {/* Stream Overlay Data */}
                <div className={`absolute top-2 left-2 px-2 py-1 rounded text-[10px] font-medium border flex items-center gap-1.5 shadow-md backdrop-blur-md ${
                  wsStatus === 'connected' 
                    ? 'bg-green-500/80 text-white border-green-500/50' 
                    : 'bg-red-500/80 text-white border-red-500/50'
                }`}>
                  <span className={`w-1.5 h-1.5 rounded-full bg-white ${wsStatus === 'connected' ? 'animate-pulse' : ''}`}></span>
                  {wsStatus === 'connected' ? '🟢 WS Connected' : '🔴 WS Disconnected'}
                </div>
              </div>

              <p className="text-xs text-slate-500 leading-relaxed mt-2 text-center">
                Live intersection feed. Keep screen visible during operation. Dashboard automatically switches to alerts during emergencies.
              </p>
            </div>
          ) : (
            <div className="p-4 flex flex-col gap-4">
              
              {/* Emergency Warning State */}
              {isEmergencyActive ? (
                <div className="bg-red-500/10 border-2 border-red-500/50 rounded-2xl p-6 shadow-[0_0_30px_rgba(239,68,68,0.2)] flex flex-col items-center text-center animate-in fade-in slide-in-from-top-4 duration-300">
                  <div className="w-16 h-16 bg-red-500 rounded-full flex items-center justify-center mb-4 animate-pulse shadow-[0_0_20px_rgba(239,68,68,0.5)]">
                    <AlertIcon className="w-8 h-8 text-white" />
                  </div>
                  <h2 className="text-3xl font-black text-white mb-2 tracking-tight">🚑 AMBULANCE DETECTED</h2>
                  <p className="text-red-200 text-sm mb-8 font-medium">Priority overriding traffic signals. Maintain visual protocol.</p>
                  
                  <button 
                    onClick={handleClearEmergency}
                    className="w-full py-4 px-6 bg-white text-red-600 font-bold text-lg rounded-xl shadow-lg active:scale-[0.98] transition-all hover:bg-slate-100 flex items-center justify-center gap-2"
                  >
                    <span>✅</span> Emergency Cleared / Reset Traffic
                  </button>
                </div>
              ) : (
                <div className="bg-slate-800/30 border border-slate-800 rounded-2xl p-6 text-center">
                  <h2 className="text-slate-300 font-medium text-lg">No Active Emergencies</h2>
                  <p className="text-slate-500 text-sm mt-1">Traffic signals operating nominally.</p>
                  
                  {/* Dev Sandbox Toggle */}
                  <button 
                    onClick={() => setIsEmergencyActive(true)} 
                    className="mt-6 text-xs text-slate-600 hover:text-slate-400 underline decoration-slate-600/50 transition-colors"
                  >
                     [Simulate Emergency]
                  </button>
                </div>
              )}

              {/* Alert History Feed */}
              <div className="mt-4">
                <h3 className="text-sm font-semibold text-slate-400 tracking-wider uppercase mb-3 px-1">Alert History</h3>
                {alerts.length === 0 ? (
                  <div className="text-center py-8 text-slate-600 text-sm border border-slate-800/50 rounded-xl border-dashed">
                    Log is empty
                  </div>
                ) : (
                  <div className="flex flex-col gap-2">
                    {alerts.map((alert) => (
                      <div key={alert.id} className="bg-slate-800/40 p-3 rounded-lg border border-slate-700/50 shadow-sm flex items-start gap-3 w-full">
                         <div className="mt-0.5">
                            {alert.message.toLowerCase().includes('emergency') || alert.message.toLowerCase().includes('ambulance') ? (
                              <div className="w-2 h-2 rounded-full bg-red-400 shadow-[0_0_8px_rgba(248,113,113,0.8)]"></div>
                            ) : (
                              <div className="w-2 h-2 rounded-full bg-slate-500"></div>
                            )}
                         </div>
                         <div className="flex-1 min-w-0">
                           <p className="text-xs font-mono text-slate-500 mb-0.5">{alert.time}</p>
                           <p className="text-sm text-slate-300 leading-snug break-words">{alert.message}</p>
                         </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}
        </main>

        {/* Bottom Navigation Space-Filler (Behind absolute bar) */}
        
        {/* Fixed Bottom Navigation */}
        <nav className="absolute bottom-0 left-0 right-0 bg-slate-900 border-t border-slate-800 pb-safe pt-2 px-2 pb-6 z-30">
          <div className="flex items-center justify-around">
            <button 
              onClick={() => setActiveTab('feed')}
              className={`flex flex-col items-center justify-center w-full py-2 gap-1 rounded-lg transition-colors ${activeTab === 'feed' ? 'text-cyan-400' : 'text-slate-500 hover:text-slate-400'}`}
            >
              <CameraIcon className={`w-6 h-6 ${activeTab === 'feed' ? 'drop-shadow-[0_0_8px_rgba(34,211,238,0.5)]' : ''}`} />
              <span className="text-[10px] font-medium tracking-wide uppercase">Live Feed</span>
            </button>
            <button 
              onClick={() => setActiveTab('alerts')}
              className={`relative flex flex-col items-center justify-center w-full py-2 gap-1 rounded-lg transition-colors ${activeTab === 'alerts' ? 'text-cyan-400' : 'text-slate-500 hover:text-slate-400'}`}
            >
              <AlertIcon className={`w-6 h-6 ${activeTab === 'alerts' ? 'drop-shadow-[0_0_8px_rgba(34,211,238,0.5)]' : ''}`} />
              <span className="text-[10px] font-medium tracking-wide uppercase">Alerts</span>
              
              {/* Notification dot if there's an active emergency and we're not on the alerts tab */}
              {isEmergencyActive && activeTab !== 'alerts' && (
                <span className="absolute top-1 right-[35%] w-2.5 h-2.5 bg-red-500 rounded-full border-2 border-slate-900 animate-pulse"></span>
              )}
            </button>
          </div>
        </nav>

      </div>
    </div>
  );
}

export default App;
