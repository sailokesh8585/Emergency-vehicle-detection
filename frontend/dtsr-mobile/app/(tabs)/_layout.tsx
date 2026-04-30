import { Tabs } from 'expo-router';
import { Ionicons } from '@expo/vector-icons';
import { useColorScheme } from 'react-native';

export default function RootLayout() {
  const colorScheme = useColorScheme();
  
  return (
    <Tabs
      screenOptions={{
        headerStyle: {
          backgroundColor: '#0f172a', // slate-900
        },
        headerTintColor: '#ffffff',
        tabBarStyle: {
          backgroundColor: '#0f172a', // slate-900
          borderTopColor: '#1e293b', // slate-800
        },
        tabBarActiveTintColor: '#06b6d4', // cyan-500
        tabBarInactiveTintColor: '#94a3b8', // slate-400
        sceneStyle: {
          backgroundColor: '#020617', // slate-950
        }
      }}
    >
      <Tabs.Screen
        name="index"
        options={{
          title: 'Live Feed',
          tabBarIcon: ({ color, size }) => (
            <Ionicons name="camera" size={size} color={color} />
          ),
        }}
      />
      <Tabs.Screen
        name="alerts"
        options={{
          title: 'Alerts',
          tabBarIcon: ({ color, size }) => (
            <Ionicons name="warning" size={size} color={color} />
          ),
        }}
      />
    </Tabs>
  );
}
