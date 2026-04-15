# Task Display Figure

## File

- `task_display.png` - Integrated panel showing all trial phases
- `task_display.svg` - Vector version

## Description

Combined figure showing the sequence of events in a single trial of the physics prediction task:

1. **Trial Start** - Red launcher ball at bottom, blue target ball in center, green target zone at top
2. **Approach** - Red ball moves toward blue ball
3. **Collision** - Balls make contact
4. **Post-Collision** - Blue ball moves toward target zone
5. **Occlusion** - Both balls disappear from view
6. **Prediction** - Participant clicks predicted landing position
7. **Confidence Rating** - Slider: "Do you believe that the red ball caused the movement of the blue ball?"

## LaTeX Usage

```latex
\begin{figure}[htbp]
    \centering
    \includegraphics[width=\textwidth]{task_display.png}
    \caption{Trial structure for the physics prediction task. [YOUR CAPTION HERE]}
    \label{fig:task_display}
\end{figure}
```

## Caption Template

**Figure X.** Trial structure for the physics prediction task showing the sequence from trial start through prediction and confidence rating. The red ball (launcher) strikes the blue ball (target), which then travels toward the green target zone. After occlusion, participants predict the landing position and rate their confidence that the collision was causal.
