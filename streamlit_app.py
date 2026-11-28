import os
import io  # Python's built-in Input/Output module for generating in-memory byte buffers
import re
from xml.sax.saxutils import escape
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import gdown
