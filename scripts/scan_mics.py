import sounddevice as sd, numpy as np

for api in sd.query_hostapis():
    for d in api['devices']:
        try:
            info = sd.query_devices(d)
            if info['max_input_channels'] < 1:
                continue
            q = []
            def cb(indata, frames, time, status):
                q.append(indata.copy())
            stream = sd.InputStream(device=d, samplerate=44100, channels=1, dtype='float32', blocksize=1024, callback=cb)
            stream.start()
            sd.sleep(1000)
            stream.stop()
            stream.close()
            if q:
                data = np.concatenate(q)
                rms = 20*np.log10(np.sqrt(np.mean(data**2)) + 1e-15)
                peak = 20*np.log10(np.max(np.abs(data)) + 1e-15)
                name = info['name'][:40]
                print(f'D{d} ({api["name"][:8]}) {name}: RMS={rms:.1f} dBFS')
        except Exception as e:
            pass
