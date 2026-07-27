import { useEffect, useRef, useState } from "react";
import {
  Camera,
  CameraOff,
  BrainCircuit,
  Hand,
  Scan,
} from "lucide-react";

import {
  FilesetResolver,
  HandLandmarker,
} from "@mediapipe/tasks-vision";

import * as tf from "@tensorflow/tfjs";

import "./App.css";

const HAND_CONNECTIONS = [
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],

  [0, 5],
  [5, 6],
  [6, 7],
  [7, 8],

  [5, 9],
  [9, 10],
  [10, 11],
  [11, 12],

  [9, 13],
  [13, 14],
  [14, 15],
  [15, 16],

  [13, 17],
  [17, 18],
  [18, 19],
  [19, 20],

  [0, 17],
];

const ACTION_MAP = {
  Thumbs_Up: "Volume Up",
  Thumbs_Down: "Volume Down",
  Palm: "Take Screenshot",
  Peace: "Next Slide",
  Fist: "Play / Pause",
  One_Finger: "Scroll Up",
  Three_Fingers: "Scroll Down",
  Four_Fingers: "Switch Window",
  OK_Sign: "Select Browser Address Bar",
  Call_Me: "Press Enter",
  Stop: "Mute / Unmute",
  Rock_Sign: "Escape",
  Index_Left: "Previous Tab",
  Index_Right: "Next Tab",
  Index_Up: "Brightness Up",
  Index_Down: "Brightness Down",
  Swipe_Left: "Back Navigation",
  Swipe_Right: "Forward Navigation",
  Swipe_Up: "Page Up",
  Swipe_Down: "Page Down",
};

function App() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);

  const streamRef = useRef(null);
  const handLandmarkerRef = useRef(null);
  const animationRef = useRef(null);

  const lastVideoTimeRef = useRef(-1);

  const gestureModelRef = useRef(null);
  const gestureLabelsRef = useRef([]);

  const [cameraActive, setCameraActive] = useState(false);
  const [status, setStatus] = useState("Loading AI...");

  const [handDetected, setHandDetected] = useState(false);
  const [landmarkCount, setLandmarkCount] = useState(0);
  const [handedness, setHandedness] = useState("—");

  const [detectedGesture, setDetectedGesture] =
    useState("Waiting...");

  const [gestureConfidence, setGestureConfidence] =
    useState(0);

  const [mappedAction, setMappedAction] =
    useState("—");

  // =========================================
  // LOAD MEDIAPIPE + GESTURE MODEL
  // =========================================
  useEffect(() => {
    let mounted = true;

    const initializeSystem = async () => {
      try {
        setStatus("Loading MediaPipe...");

        // -------------------------
        // MediaPipe
        // -------------------------
        const vision =
          await FilesetResolver.forVisionTasks(
            "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
          );

        const handLandmarker =
          await HandLandmarker.createFromOptions(
            vision,
            {
              baseOptions: {
                modelAssetPath:
                  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",

                delegate: "GPU",
              },

              runningMode: "VIDEO",

              numHands: 1,

              minHandDetectionConfidence: 0.7,
              minHandPresenceConfidence: 0.7,
              minTrackingConfidence: 0.7,
            }
          );

        if (!mounted) return;

        handLandmarkerRef.current =
          handLandmarker;

        setStatus("Loading Neural Network...");

        // -------------------------
        // Neural Network JSON
        // -------------------------
        const response = await fetch(
          "/model/gesture_model.json"
        );

        if (!response.ok) {
          throw new Error(
            "gesture_model.json could not be loaded."
          );
        }

        const data = await response.json();

        gestureLabelsRef.current =
          data.labels;

        const denseLayers =
          data.layers.filter(
            (layer) =>
              layer.class_name === "Dense"
          );

        if (denseLayers.length === 0) {
          throw new Error(
            "No Dense layers found in exported model."
          );
        }

        const model = tf.sequential();

        denseLayers.forEach(
          (layer, index) => {
            const [kernel, bias] =
              layer.weights;

            model.add(
              tf.layers.dense({
                units: bias.length,

                activation:
                  index ===
                  denseLayers.length - 1
                    ? "softmax"
                    : "relu",

                inputShape:
                  index === 0
                    ? [kernel.length]
                    : undefined,
              })
            );
          }
        );

        model.build([null, 63]);

        denseLayers.forEach(
          (layer, index) => {
            const [kernel, bias] =
              layer.weights;

            const kernelTensor =
              tf.tensor2d(kernel);

            const biasTensor =
              tf.tensor1d(bias);

            model.layers[index].setWeights([
              kernelTensor,
              biasTensor,
            ]);

            kernelTensor.dispose();
            biasTensor.dispose();
          }
        );

        gestureModelRef.current =
          model;

        console.log(
          "Gesture model loaded successfully."
        );

        console.log(
          "Gesture labels:",
          gestureLabelsRef.current
        );

        setStatus("AI Ready");
      } catch (error) {
        console.error(
          "Initialization error:",
          error
        );

        if (mounted) {
          setStatus("AI Loading Failed");
        }
      }
    };

    initializeSystem();

    return () => {
      mounted = false;

      if (animationRef.current) {
        cancelAnimationFrame(
          animationRef.current
        );
      }

      if (
        handLandmarkerRef.current
      ) {
        handLandmarkerRef.current.close();
      }

      if (gestureModelRef.current) {
        gestureModelRef.current.dispose();
      }
    };
  }, []);

  // =========================================
  // START CAMERA
  // =========================================
  const startCamera = async () => {
    try {
      if (
        !handLandmarkerRef.current ||
        !gestureModelRef.current
      ) {
        setStatus(
          "AI is still loading..."
        );
        return;
      }

      setStatus("Starting Camera...");

      const stream =
        await navigator.mediaDevices.getUserMedia(
          {
            video: {
              width: {
                ideal: 1280,
              },

              height: {
                ideal: 720,
              },

              facingMode: "user",
            },

            audio: false,
          }
        );

      streamRef.current = stream;

      if (videoRef.current) {
        videoRef.current.srcObject =
          stream;

        videoRef.current.onloadeddata =
          () => {
            setCameraActive(true);

            setStatus(
              "Tracking Active"
            );

            predictWebcam();
          };
      }
    } catch (error) {
      console.error(
        "Camera error:",
        error
      );

      setStatus(
        "Camera Permission Denied"
      );
    }
  };

  // =========================================
  // STOP CAMERA
  // =========================================
  const stopCamera = () => {
    if (animationRef.current) {
      cancelAnimationFrame(
        animationRef.current
      );

      animationRef.current = null;
    }

    if (streamRef.current) {
      streamRef.current
        .getTracks()
        .forEach((track) =>
          track.stop()
        );

      streamRef.current = null;
    }

    if (videoRef.current) {
      videoRef.current.srcObject =
        null;
    }

    clearCanvas();

    setCameraActive(false);

    setHandDetected(false);

    setLandmarkCount(0);

    setHandedness("—");

    setDetectedGesture(
      "Waiting..."
    );

    setGestureConfidence(0);

    setMappedAction("—");

    setStatus("Camera Stopped");
  };

  // =========================================
  // CLEAR CANVAS
  // =========================================
  const clearCanvas = () => {
    const canvas =
      canvasRef.current;

    if (!canvas) return;

    const ctx =
      canvas.getContext("2d");

    ctx.clearRect(
      0,
      0,
      canvas.width,
      canvas.height
    );
  };

  // =========================================
  // DRAW HAND LANDMARKS
  // =========================================
  const drawHand = (landmarks) => {
    const canvas =
      canvasRef.current;

    const video =
      videoRef.current;

    if (!canvas || !video) {
      return;
    }

    canvas.width =
      video.videoWidth;

    canvas.height =
      video.videoHeight;

    const ctx =
      canvas.getContext("2d");

    ctx.clearRect(
      0,
      0,
      canvas.width,
      canvas.height
    );

    ctx.save();

    // Mirror drawing because video is mirrored
    ctx.translate(
      canvas.width,
      0
    );

    ctx.scale(-1, 1);

    // -------------------------
    // Connections
    // -------------------------
    ctx.lineWidth = 4;

    ctx.strokeStyle =
      "#7c3aed";

    HAND_CONNECTIONS.forEach(
      ([start, end]) => {
        const p1 =
          landmarks[start];

        const p2 =
          landmarks[end];

        ctx.beginPath();

        ctx.moveTo(
          p1.x * canvas.width,
          p1.y * canvas.height
        );

        ctx.lineTo(
          p2.x * canvas.width,
          p2.y * canvas.height
        );

        ctx.stroke();
      }
    );

    // -------------------------
    // Points
    // -------------------------
    const colors = [
      "#7c3aed",
      "#2563eb",
      "#06b6d4",
      "#ec4899",
      "#f59e0b",
    ];

    landmarks.forEach(
      (point, index) => {
        const x =
          point.x *
          canvas.width;

        const y =
          point.y *
          canvas.height;

        ctx.beginPath();

        ctx.arc(
          x,
          y,
          index === 0 ? 8 : 6,
          0,
          Math.PI * 2
        );

        ctx.fillStyle =
          colors[
            index %
              colors.length
          ];

        ctx.fill();

        ctx.lineWidth = 2;

        ctx.strokeStyle =
          "#ffffff";

        ctx.stroke();
      }
    );

    ctx.restore();
  };

  // =========================================
  // CLASSIFY GESTURE
  // =========================================
  const classifyGesture = async (
    landmarks
  ) => {
    if (
      !gestureModelRef.current
    ) {
      return;
    }

    const features = [];

    landmarks.forEach((lm) => {
      features.push(
        lm.x,
        lm.y,
        lm.z
      );
    });

    if (features.length !== 63) {
      console.warn(
        "Expected 63 features but got:",
        features.length
      );

      return;
    }

    const input =
      tf.tensor2d(
        [features],
        [1, 63]
      );

    const prediction =
      gestureModelRef.current.predict(
        input
      );

    const values =
      await prediction.data();

    input.dispose();
    prediction.dispose();

    let bestIndex = 0;

    for (
      let i = 1;
      i < values.length;
      i++
    ) {
      if (
        values[i] >
        values[bestIndex]
      ) {
        bestIndex = i;
      }
    }

    const confidence =
      values[bestIndex];

    const gesture =
      gestureLabelsRef.current[
        bestIndex
      ] || "Unknown";

    // -------------------------
    // Threshold
    // -------------------------
    if (confidence >= 0.6) {
      setDetectedGesture(
        gesture
      );

      setGestureConfidence(
        confidence
      );

      setMappedAction(
        ACTION_MAP[gesture] ||
          "Recognition Only"
      );
    } else {
      setDetectedGesture(
        "Uncertain"
      );

      setGestureConfidence(
        confidence
      );

      setMappedAction("—");
    }
  };

  // =========================================
  // LIVE WEBCAM LOOP
  // =========================================
  const predictWebcam = () => {
    const video =
      videoRef.current;

    const handLandmarker =
      handLandmarkerRef.current;

    if (
      !video ||
      !handLandmarker ||
      video.readyState < 2
    ) {
      animationRef.current =
        requestAnimationFrame(
          predictWebcam
        );

      return;
    }

    if (
      video.currentTime !==
      lastVideoTimeRef.current
    ) {
      lastVideoTimeRef.current =
        video.currentTime;

      const timestamp =
        performance.now();

      const results =
        handLandmarker.detectForVideo(
          video,
          timestamp
        );

      if (
        results.landmarks &&
        results.landmarks.length >
          0
      ) {
        const landmarks =
          results.landmarks[0];

        drawHand(landmarks);

        setHandDetected(true);

        setLandmarkCount(
          landmarks.length
        );

        const detectedHand =
          results.handedness?.[0]?.[0]
            ?.categoryName;

        setHandedness(
          detectedHand ||
            "Detected"
        );

        classifyGesture(
          landmarks
        );
      } else {
        clearCanvas();

        setHandDetected(false);

        setLandmarkCount(0);

        setHandedness("—");

        setDetectedGesture(
          "Waiting..."
        );

        setGestureConfidence(
          0
        );

        setMappedAction("—");
      }
    }

    animationRef.current =
      requestAnimationFrame(
        predictWebcam
      );
  };

  return (
    <div className="app">
      {/* =====================================
          NAVBAR
      ====================================== */}

      <nav className="navbar">
        <div className="brand">
          <div className="brandIcon">
            <Hand size={24} />
          </div>

          <div>
            <h2>GestureAI</h2>

            <span>
              Intelligent Touchless
              Interaction
            </span>
          </div>
        </div>

        <div className="navBadge">
          <span className="liveDot" />

          Neural Network System
        </div>
      </nav>

      <main>
        {/* =====================================
            HERO
        ====================================== */}

        <section className="hero">
          <div className="heroBadge">
            <BrainCircuit
              size={17}
            />

            AI • COMPUTER VISION • HCI
          </div>

          <h1>
            Control Technology
            <span>
              {" "}
              With Your Hands.
            </span>
          </h1>

          <p>
            Real-time hand gesture
            recognition powered by
            MediaPipe, computer vision,
            custom neural networks and
            intelligent landmark analysis.
          </p>
        </section>

        {/* =====================================
            WORKSPACE
        ====================================== */}

        <section className="workspace">
          {/* CAMERA */}

          <div className="cameraPanel">
            <div className="panelHeader">
              <div>
                <p className="eyebrow">
                  LIVE INPUT
                </p>

                <h2>
                  Hand Tracking Camera
                </h2>
              </div>

              <div
                className={`status ${
                  cameraActive
                    ? "statusActive"
                    : ""
                }`}
              >
                <span />

                {status}
              </div>
            </div>

            <div className="videoContainer">
              <video
                ref={videoRef}
                autoPlay
                playsInline
                muted
                className={
                  cameraActive
                    ? "videoVisible"
                    : ""
                }
              />

              <canvas
                ref={canvasRef}
                className="handCanvas"
              />

              {!cameraActive && (
                <div className="cameraPlaceholder">
                  <div className="scanIcon">
                    <Scan size={55} />
                  </div>

                  <h3>
                    Camera is currently
                    inactive
                  </h3>

                  <p>
                    Enable your webcam to
                    begin real-time AI hand
                    tracking and gesture
                    recognition.
                  </p>
                </div>
              )}

              <div className="corner topLeft" />

              <div className="corner topRight" />

              <div className="corner bottomLeft" />

              <div className="corner bottomRight" />
            </div>

            <div className="cameraControls">
              {!cameraActive ? (
                <button
                  className="primaryButton"
                  onClick={
                    startCamera
                  }
                >
                  <Camera size={19} />

                  Start Camera
                </button>
              ) : (
                <button
                  className="stopButton"
                  onClick={
                    stopCamera
                  }
                >
                  <CameraOff
                    size={19}
                  />

                  Stop Camera
                </button>
              )}
            </div>
          </div>

          {/* =================================
              AI PREDICTION
          ================================== */}

          <aside className="predictionPanel">
            <p className="eyebrow">
              AI PREDICTION
            </p>

            <div className="predictionIcon">
              <Hand size={42} />
            </div>

            <p className="smallLabel">
              DETECTED GESTURE
            </p>

            <h2>
              {detectedGesture}
            </h2>

            {/* TRACKING INFO */}

            <div className="trackingInfo">
              <div>
                <span>
                  Landmarks
                </span>

                <strong>
                  {landmarkCount}/21
                </strong>
              </div>

              <div>
                <span>
                  Hand
                </span>

                <strong>
                  {handedness}
                </strong>
              </div>
            </div>

            {/* CONFIDENCE */}

            <div className="confidence">
              <div className="confidenceHeader">
                <span>
                  Prediction Confidence
                </span>

                <strong>
                  {(
                    gestureConfidence *
                    100
                  ).toFixed(1)}
                  %
                </strong>
              </div>

              <div className="confidenceTrack">
                <div
                  className="confidenceFill"
                  style={{
                    width: `${
                      gestureConfidence *
                      100
                    }%`,
                  }}
                />
              </div>
            </div>

            {/* ACTION */}

            <div className="actionBox">
              <span>
                Mapped Action
              </span>

              <strong>
                {mappedAction}
              </strong>
            </div>

            {/* HAND STATUS */}

            <div
              className="actionBox"
              style={{
                marginTop: "12px",
              }}
            >
              <span>
                Tracking Status
              </span>

              <strong>
                {handDetected
                  ? "21-point hand tracking active"
                  : "Waiting for hand"}
              </strong>
            </div>
          </aside>
        </section>

        {/* =====================================
            STATS
        ====================================== */}

        <section className="stats">
          <div>
            <strong>20</strong>

            <span>
              Gesture Classes
            </span>
          </div>

          <div>
            <strong>21</strong>

            <span>
              Hand Landmarks
            </span>
          </div>

          <div>
            <strong>63</strong>

            <span>
              Spatial Features
            </span>
          </div>

          <div>
            <strong>
              REAL-TIME
            </strong>

            <span>
              AI Recognition
            </span>
          </div>
        </section>
{/* =====================================
    ABOUT PROJECT
====================================== */}

<section className="portfolioSection">
  <div className="sectionHeading">
    <p className="eyebrow">ABOUT THE PROJECT</p>

    <h2>
      Intelligent Gesture Recognition
      <span> Beyond a Simple Webcam Demo</span>
    </h2>

    <p>
      GestureAI is a real-time AI-based hand gesture recognition and
      touchless computer control system built using computer vision,
      MediaPipe hand landmark detection, and a custom-trained neural
      network.
    </p>
  </div>

  <div className="aboutGrid">
    <div className="infoCard purpleCard">
      <h3>20 Gesture Classes</h3>

      <p>
        The system recognizes twenty different static and directional
        hand gestures using 21 three-dimensional hand landmarks.
      </p>
    </div>

    <div className="infoCard blueCard">
      <h3>Custom Neural Network</h3>

      <p>
        A neural network is trained on a custom dataset containing
        landmark coordinates collected from real hand gestures.
      </p>
    </div>

    <div className="infoCard pinkCard">
      <h3>Real-Time Recognition</h3>

      <p>
        Webcam frames are processed continuously to provide live gesture
        prediction and confidence scores.
      </p>
    </div>

    <div className="infoCard orangeCard">
      <h3>Touchless Automation</h3>

      <p>
        The full Python desktop version converts recognized gestures
        into real operating-system commands using PyAutoGUI.
      </p>
    </div>
  </div>
</section>


{/* =====================================
    LIVE DEMO EXPLANATION
====================================== */}

<section className="portfolioSection">
  <div className="demoNotice">
    <div>
      <p className="eyebrow">LIVE WEB DEMONSTRATION</p>

      <h2>What You Are Testing Here</h2>

      <p>
        This deployed version demonstrates the AI recognition engine
        directly inside your browser. Your webcam feed is processed
        locally to detect hand landmarks and classify gestures using the
        trained neural network.
      </p>

      <p>
        Due to browser security restrictions, this web version displays
        the mapped operating-system action instead of directly
        controlling your computer.
      </p>
    </div>

    <div className="demoBadge">
      LIVE
      <span>Browser AI</span>
    </div>
  </div>
</section>


{/* =====================================
    HOW IT WORKS
====================================== */}

<section className="portfolioSection">
  <div className="sectionHeading">
    <p className="eyebrow">SYSTEM PIPELINE</p>

    <h2>How GestureAI Works</h2>
  </div>

  <div className="pipeline">
    {[
      ["01", "Webcam Input", "Real-time video frames are captured."],
      ["02", "MediaPipe", "21 hand landmarks are detected."],
      ["03", "Feature Extraction", "63 X, Y and Z spatial features are generated."],
      ["04", "Neural Network", "The trained model classifies the gesture."],
      ["05", "Gesture Prediction", "Gesture name and confidence are produced."],
      ["06", "Action Mapping", "Desktop version converts the gesture into OS control."],
    ].map(([number, title, description]) => (
      <div className="pipelineCard" key={number}>
        <span>{number}</span>

        <h3>{title}</h3>

        <p>{description}</p>
      </div>
    ))}
  </div>
</section>


{/* =====================================
    GESTURES + ACTIONS
====================================== */}

<section className="portfolioSection">
  <div className="sectionHeading">
    <p className="eyebrow">GESTURE LIBRARY</p>

    <h2>20 Recognized Gestures & Actions</h2>

    <p>
      All twenty classes are recognized by the neural network. The full
      desktop application maps them to operating-system automation.
    </p>
  </div>

  <div className="gestureGrid">
    {[
      ["👍", "Thumbs Up", "Volume Up"],
      ["👎", "Thumbs Down", "Volume Down"],
      ["✋", "Palm", "Screenshot"],
      ["✊", "Fist", "Play / Pause"],
      ["✌", "Peace", "Next Slide"],
      ["☝", "One Finger", "Scroll Up"],
      ["🤟", "Three Fingers", "Scroll Down"],
      ["🖐", "Four Fingers", "Switch Window"],
      ["👌", "OK Sign", "Address Bar"],
      ["🤙", "Call Me", "Enter"],
      ["🛑", "Stop", "Mute / Unmute"],
      ["🤘", "Rock Sign", "Escape"],
      ["👈", "Index Left", "Previous Tab"],
      ["👉", "Index Right", "Next Tab"],
      ["👆", "Index Up", "Brightness Up"],
      ["👇", "Index Down", "Brightness Down"],
      ["⬅", "Swipe Left", "Back Navigation"],
      ["➡", "Swipe Right", "Forward Navigation"],
      ["⬆", "Swipe Up", "Page Up"],
      ["⬇", "Swipe Down", "Page Down"],
    ].map(([icon, gesture, action]) => (
      <div className="gestureCard" key={gesture}>
        <div className="gestureEmoji">{icon}</div>

        <div>
          <h3>{gesture}</h3>
          <p>{action}</p>
        </div>
      </div>
    ))}
  </div>
</section>


{/* =====================================
    DESKTOP VERSION
====================================== */}

<section className="portfolioSection">
  <div className="desktopShowcase">
    <div>
      <p className="eyebrow">FULL DESKTOP APPLICATION</p>

      <h2>Real Operating-System Control</h2>

      <p>
        The Python desktop implementation uses OpenCV, MediaPipe,
        TensorFlow, and PyAutoGUI to perform real computer-control
        operations after gesture recognition.
      </p>

      <div className="desktopFeatures">
        <span>System Volume</span>
        <span>Display Brightness</span>
        <span>Media Playback</span>
        <span>Screenshot Capture</span>
        <span>Browser Navigation</span>
        <span>Window Switching</span>
        <span>Scrolling</span>
        <span>Presentation Control</span>
      </div>
    </div>

    <div className="desktopVisual">
      <div className="desktopCircle">AI</div>
      <strong>Gesture → OS Action</strong>
      <span>Python Desktop Version</span>
    </div>
  </div>
</section>


{/* =====================================
    PROJECT HIGHLIGHTS
====================================== */}

<section className="portfolioSection">
  <div className="sectionHeading">
    <p className="eyebrow">PROJECT HIGHLIGHTS</p>

    <h2>Built Across AI & Computer Vision</h2>
  </div>

  <div className="highlightGrid">
    <div>
      <strong>21</strong>
      <span>MediaPipe Hand Landmarks</span>
    </div>

    <div>
      <strong>63</strong>
      <span>Neural Network Input Features</span>
    </div>

    <div>
      <strong>20</strong>
      <span>Gesture Classes</span>
    </div>

    <div>
      <strong>20</strong>
      <span>Mapped Desktop Actions</span>
    </div>
  </div>
</section>
        {/* =====================================
            TECHNOLOGY
        ====================================== */}

        <section className="technology">
          <p className="eyebrow">
            TECHNOLOGY STACK
          </p>

          <div className="techTags">
            <span>
              MediaPipe
            </span>

            <span>
              Neural Networks
            </span>

            <span>
              TensorFlow.js
            </span>

            <span>
              Computer Vision
            </span>

            <span>
              Python
            </span>

            <span>
              React
            </span>
          </div>
        </section>
      </main>

      {/* =====================================
          FOOTER
      ====================================== */}

      <footer>
        <p>
          AI-Based Real-Time Hand
          Gesture Recognition &
          Touchless Computer Control
          System
        </p>

        <span>
          Portfolio Project
        </span>
      </footer>
    </div>
  );
}

export default App;