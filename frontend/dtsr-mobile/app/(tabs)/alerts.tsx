import { View, Text, StyleSheet, Vibration, ActivityIndicator } from 'react-native';
import { useEffect, useState } from 'react';
import * as Network from 'expo-network';

export default function AlertsScreen() {
  const [active, setActive] = useState(false);
  const [foundIp, setFoundIp] = useState<string | null>(null);

  useEffect(() => {
    discoverAndListen();
  }, []);

  const discoverAndListen = async () => {
    const info = await Network.getIpAddressAsync();
    const subnet = info.substring(0, info.lastIndexOf('.'));
    
    // Quick scan for the backend
    for (let i = 1; i < 255; i++) {
      const testIp = `${subnet}.${i}`;
      fetch(`http://${testIp}:8000/`).then(res => res.json()).then(data => {
        if (data.status && data.status.includes('DTSR')) {
          setFoundIp(testIp);
          const ws = new WebSocket(`ws://${testIp}:8000/ws`);
          ws.onmessage = (e) => {
            if (JSON.parse(e.data).type === 'ambulance_alert') {
              setActive(true);
              Vibration.vibrate([0, 500, 200, 500], true);
            }
          };
        }
      }).catch(() => {});
    }
  };

  if (!foundIp) return <ActivityIndicator style={{flex:1, backgroundColor: '#020617'}} />;

  return (
    <View style={[styles.container, { backgroundColor: active ? '#7f1d1d' : '#020617' }]}>
      <Text style={styles.txt}>{active ? '🚑 AMBULANCE DETECTED' : '🛡️ GRID SECURE'}</Text>
      {active && (
        <TouchableOpacity onPress={() => { setActive(false); Vibration.cancel(); }} style={styles.btn}>
            <Text>CLEAR</Text>
        </TouchableOpacity>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, alignItems: 'center', justifyContent: 'center' },
  txt: { color: 'white', fontWeight: 'bold', fontSize: 20 },
  btn: { marginTop: 40, backgroundColor: 'white', padding: 20, borderRadius: 10 }
});