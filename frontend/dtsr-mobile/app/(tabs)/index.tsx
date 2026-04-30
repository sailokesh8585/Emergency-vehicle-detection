import { View, Text, StyleSheet, Dimensions, ScrollView, ActivityIndicator } from 'react-native';
import { useEffect, useState, useRef } from 'react';
import { WebView } from 'react-native-webview';
import * as Network from 'expo-network'; // 🚨 Needs 'npx expo install expo-network'

export default function LiveFeedScreen() {
  const [targetIp, setTargetIp] = useState<string | null>(null);
  const [status, setStatus] = useState('Initializing Scanner...');
  const [camCount, setCamCount] = useState(1);
  const [refreshKey, setRefreshKey] = useState(Date.now());

  useEffect(() => {
    autoDiscover();
  }, []);

  const autoDiscover = async () => {
    try {
      const info = await Network.getIpAddressAsync();
      const subnet = info.substring(0, info.lastIndexOf('.'));
      setStatus(`Scanning Subnet: ${subnet}.x`);

      // 🚨 Scan the most likely range (last 20 IPs and first 50)
      const scanRange = [150, 151, 152, 100, 101, ...Array.from({length: 50}, (_, i) => i + 1)];
      
      for (let i of scanRange) {
        const testIp = `${subnet}.${i}`;
        try {
          const controller = new AbortController();
          const timeoutId = setTimeout(() => controller.abort(), 100); // Fast ping

          const response = await fetch(`http://${testIp}:8000/`, { signal: controller.signal });
          const data = await response.json();

          if (data.status && data.status.includes('DTSR')) {
            setTargetIp(testIp);
            setStatus('Connected to Command Center');
            return; // 🎯 Found it!
          }
        } catch (e) {
          // Keep looking...
        }
      }
      setStatus('Laptop not found. Is the Backend running?');
    } catch (e) {
      setStatus('Network Error');
    }
  };

  if (!targetIp) {
    return (
      <View style={styles.loader}>
        <ActivityIndicator size="large" color="#06b6d4" />
        <Text style={styles.statusText}>{status}</Text>
      </View>
    );
  }

  const STREAM_BASE = `http://${targetIp}:8001/cam/`;

  return (
    <View style={styles.container}>
      <View style={styles.header}>
        <Text style={styles.title}>DTSR // AUTO-DETECTED GRID</Text>
        <Text style={styles.ipText}>IP: {targetIp}</Text>
      </View>

      <ScrollView contentContainerStyle={styles.grid}>
        {Array.from({ length: camCount }).map((_, i) => (
          <View key={i} style={styles.box}>
            <WebView
              originWhitelist={['*']}
              source={{ html: `<html><body style="margin:0;background:black;"><img src="${STREAM_BASE}${i}?t=${refreshKey}" style="width:100%;height:auto;"/></body></html>` }}
              style={{ flex: 1, backgroundColor: '#000' }}
              androidLayerType="software"
            />
          </View>
        ))}
      </ScrollView>
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#020617', paddingTop: 60 },
  header: { paddingHorizontal: 20, marginBottom: 20 },
  title: { color: '#f8fafc', fontSize: 14, fontWeight: 'bold' },
  ipText: { color: '#06b6d4', fontSize: 10, fontFamily: 'monospace' },
  grid: { flexDirection: 'row', flexWrap: 'wrap', gap: 10, justifyContent: 'center' },
  box: { width: '90%', height: 250, backgroundColor: '#000', borderRadius: 10, overflow: 'hidden', borderWidth: 1, borderColor: '#1e293b' },
  loader: { flex: 1, backgroundColor: '#020617', justifyContent: 'center', alignItems: 'center' },
  statusText: { color: '#64748b', marginTop: 20, fontSize: 12 }
});