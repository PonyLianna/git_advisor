import { createApp } from "vue";
import { createPinia } from "pinia";
import {
  ArcElement,
  BarElement,
  CategoryScale,
  Chart as ChartJS,
  Legend,
  LinearScale,
  LineElement,
  PointElement,
  Title,
  Tooltip,
} from "chart.js";
import "./styles/tokens.css";
import "./styles/base.css";
import App from "./App.vue";

ChartJS.register(
  ArcElement,
  BarElement,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend,
);

const app = createApp(App);
app.use(createPinia());
app.mount("#app");
