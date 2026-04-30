import React, { useState, useEffect, useRef } from 'react';
import {
  StyleSheet,
  Text,
  View,
  ScrollView,
  TouchableOpacity,
  Image,
  Vibration,
  Platform,
  Linking,
  SafeAreaView,
  StatusBar
} from 'react-native';
import { WebView } from 'react-native-webview';
import { Audio } from 'expo-av';
import * as Haptics from 'expo-haptics';

// 🌐 UPDATED NETWORK CONFIG
const PC_IP = '10.148.41.150'; 
const BACKEND_URL = `http://${PC_IP}:8000`;
const WS_URL = `ws://${PC_IP}:8000/ws`; 
const STREAM_BASE = `http://${PC_IP}:8001/cam`;
export default function App() {
  const [connected, setConnected] = useState(false);
  const [activeTab, setActiveTab] = useState('Cameras');
  const [cameras, setCameras] = useState([]);
  const [socketError, setSocketError] = useState(false);
  const [alertActive, setAlertActive] = useState(false);
  const [currentAlert, setCurrentAlert] = useState(null);
  const [alertHistory, setAlertHistory] = useState([]);

  const wsRef = useRef(null);
  const alarmSoundRef = useRef(null);

  useEffect(() => {
    setupAudio();
    fetchInitialData();
    connectWebSocket();

    return () => {
      if (wsRef.current) wsRef.current.close();
      stopAlarm();
    };
  }, []);

  const setupAudio = async () => {
    try {
      await Audio.setAudioModeAsync({
        playsInSilentModeIOS: true,
        staysActiveInBackground: true,
        shouldDuckAndroid: true,
      });
    } catch (err) { console.log('Audio setup error:', err); }
  };

  const fetchInitialData = async () => {
    try {
      setSocketError(false);
      const srcRes = await fetch(`${BACKEND_URL}/detection/sources`);
      const srcData = await srcRes.json();
      if (srcData && srcData.names) {
        setCameras(srcData.names.map((name, i) => ({
          id: i, name, ambulanceDetected: false,
        })));
      }

      const histRes = await fetch(`${BACKEND_URL}/alerts/history?limit=30`);
      const histData = await histRes.json();
      if (Array.isArray(histData)) setAlertHistory(histData);
    } catch (err) {
      setSocketError(true);
      console.log('Fetch error:', err);
    }
  };

  const connectWebSocket = () => {
    if (wsRef.current) wsRef.current.close();
    const ws = new WebSocket(WS_URL);
    wsRef.current = ws;

    ws.onopen = () => { setConnected(true); setSocketError(false); };
    ws.onclose = () => { setConnected(false); setTimeout(connectWebSocket, 3000); };
    ws.onmessage = (e) => {
      try {
        const payload = JSON.parse(e.data);
        if (payload.type === 'detection_update') {
            setCameras(prev => prev.map(c => 
                c.id === payload.data.cam_id ? { ...c, ...payload.data } : c
            ));
        } else if (payload.type === 'ambulance_alert') {
            triggerAlarm(payload.data);
        }
      } catch (err) { console.log("WS Error:", err); }
    };
  };

  const triggerAlarm = async (data) => {
    setAlertActive(true);
    setCurrentAlert(data);
    setActiveTab('Alerts');
    setAlertHistory(prev => [data, ...prev]);
    
    Haptics.notificationAsync(Haptics.NotificationFeedbackType.Error).catch(() => {});
    Vibration.vibrate([0, 500, 200, 500], true);

    try {
      const { sound } = await Audio.Sound.createAsync(
        { uri: 'https://www.soundjay.com/transportation/sounds/ambulance-siren-1.mp3' },
        { shouldPlay: true, isLooping: true }
      );
      alarmSoundRef.current = sound;
    } catch (err) { console.log('Audio Error:', err); }
  };

  const stopAlarm = async () => {
    Vibration.cancel();
    setAlertActive(false);
    if (alarmSoundRef.current) {
        await alarmSoundRef.current.stopAsync();
        await alarmSoundRef.current.unloadAsync();
        alarmSoundRef.current = null;
    }
  };

  return (
    <SafeAreaView style={styles.container}>
      <StatusBar barStyle="light-content" />
      
      {/* Header */}
      <View style={styles.header}>
        <View style={styles.badge}>
            <View style={[styles.dot, { backgroundColor: connected ? '#22c55e' : '#ef4444' }]} />
            <Text style={styles.headerText}>{connected ? 'ONLINE' : 'OFFLINE'}</Text>
        </View>
        <Text style={styles.headerIp}>{PC_IP}</Text>
      </View>

      {/* Main Content */}
      <View style={styles.content}>
        {activeTab === 'Cameras' ? (
          <ScrollView style={{padding: 16}}>
            {cameras.map(cam => (
              <View key={cam.id} style={[styles.card, cam.ambulanceDetected && styles.alertCard]}>
                <Text style={styles.camName}>{cam.name}</Text>
                <View style={styles.stream}>
                    <WebView 
                        originWhitelist={['*']}
                        source={{ html: `<html><body style="margin:0;background:#000;"><img src="${STREAM_BASE}/${cam.id}" style="width:100%;height:auto;"/></body></html>` }}
                        scrollEnabled={false}
                        androidLayerType="hardware"
                    />
                </View>
                <Text style={styles.stats}> {cam.vehicleCount}</Text>
              </View>
            ))}
          </ScrollView>
        ) : (
          <ScrollView style={{padding: 16}}>
             <View style={[styles.statusBox, alertActive ? styles.bgRed : styles.bgGreen]}>
                <Text style={styles.statusTitle}>{alertActive ? '🚨 EMERGENCY' : '✅ ALL CLEAR'}</Text>
             </View>
             {alertActive && (
                 <TouchableOpacity style={styles.ackBtn} onPress={stopAlarm}>
                    <Text style={styles.ackText}>ACKNOWLEDGE</Text>
                 </TouchableOpacity>
             )}
          </ScrollView>
        )}
      </View>

      {/* Footer Tabs */}
      <View style={styles.tabBar}>
        <TouchableOpacity style={styles.tab} onPress={() => setActiveTab('Cameras')}>
            <Text style={{color: activeTab === 'Cameras' ? '#3b82f6' : '#94a3b8'}}>Cameras</Text>
        </TouchableOpacity>
        <TouchableOpacity style={styles.tab} onPress={() => setActiveTab('Alerts')}>
            <Text style={{color: activeTab === 'Alerts' ? '#3b82f6' : '#94a3b8'}}>Alerts</Text>
        </TouchableOpacity>
      </View>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#0a0f1e' },
  content: { flex: 1 },
  header: { flexDirection: 'row', justifyContent: 'space-between', padding: 16, borderBottomWidth: 1, borderBottomColor: '#1e293b' },
  badge: { flexDirection: 'row', alignItems: 'center' },
  dot: { width: 8, height: 8, borderRadius: 4, marginRight: 6 },
  headerText: { color: '#fff', fontSize: 12, fontWeight: 'bold' },
  headerIp: { color: '#94a3b8', fontSize: 12 },
  card: { backgroundColor: '#0f172a', borderRadius: 12, marginBottom: 16, overflow: 'hidden', borderWidth: 1, borderColor: '#1e293b' },
  alertCard: { borderColor: '#ef4444', borderWidth: 2 },
  camName: { color: '#fff', padding: 12, fontWeight: 'bold' },
  stream: { height: 200, backgroundColor: '#000' },
  stats: { color: '#94a3b8', padding: 12, fontSize: 12 },
  tabBar: { flexDirection: 'row', backgroundColor: '#0f172a', borderTopWidth: 1, borderTopColor: '#1e293b' },
  tab: { flex: 1, padding: 20, alignItems: 'center' },
  statusBox: { padding: 30, borderRadius: 12, alignItems: 'center', marginBottom: 20 },
  bgRed: { backgroundColor: 'rgba(239, 68, 68, 0.2)', borderWidth: 1, borderColor: '#ef4444' },
  bgGreen: { backgroundColor: 'rgba(34, 197, 94, 0.1)', borderWidth: 1, borderColor: '#22c55e' },
  statusTitle: { color: '#fff', fontWeight: 'bold' },
  ackBtn: { backgroundColor: '#fff', padding: 15, borderRadius: 8, alignItems: 'center' },
  ackText: { fontWeight: 'bold', color: '#000' }
});